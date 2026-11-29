"""Last-layer hidden states. B = batch, L = sequence length, D = hidden size, P = requested positions per row; Q / K = query /
key positions (= L), H = attention heads, F = full-attention layers."""
import torch
import transformers
from transformers import AutoConfig


def load_model(path, dtype=torch.bfloat16, **kw):
    """The checkpoint's own architecture (e.g. Qwen3_5ForConditionalGeneration), eval mode."""
    cls = getattr(transformers, AutoConfig.from_pretrained(path).architectures[0])
    return cls.from_pretrained(path, dtype=dtype, **kw).eval()


def final_norm(model) -> torch.nn.Module:
    """The final norm of the text decoder: its output is the post-norm last-layer state (the lm_head input)."""
    return model.get_decoder().norm


@torch.no_grad()
def states_at(model, input_ids_BL, attention_mask_BL, pos_BP) -> torch.Tensor:
    """Post-norm last-layer states at pos_BP -> [B, P, D], captured by a forward hook on the final norm
    (one layer only; output_hidden_states=True would return every layer). logits_to_keep=1 skips full logits."""
    cap = {}
    handle = final_norm(model).register_forward_hook(lambda m, i, o: cap.__setitem__("x_BLD", o))
    try:
        model(input_ids=input_ids_BL, attention_mask=attention_mask_BL, logits_to_keep=1, use_cache=False)
    finally:
        handle.remove()
    x_BLD = cap["x_BLD"]
    return torch.gather(x_BLD, 1, pos_BP[..., None].expand(-1, -1, x_BLD.shape[-1]))


def full_attention_layers(model) -> list[int]:
    """Decoder layers with an attention row (Qwen3.5/3.6: one full-attention layer per full_attention_interval; the
    linear-attention layers have none)."""
    return [i for i, layer in enumerate(model.get_decoder().layers) if layer.block_type == "full_attention"]


def by_distance(x_BQK: torch.Tensor) -> torch.Tensor:
    """y[b, q, d] = x[b, q, q - d] for d <= q (entries with d > q are garbage). One strided view of the flipped matrix."""
    B, L, _ = x_BQK.shape
    return x_BQK.flip(-1).contiguous().as_strided((B, L, L), (L * L, L - 1, 1), L - 1)


def head_scores(w_BHQK, later_BQK, valid_BL) -> tuple[torch.Tensor, ...]:
    """Per head, the attention each key receives from later valid queries: H2O's accumulated sum, that sum over the number of
    later queries (mean), and the mean of w[q, k] / base[q - k] (dist), base[d] = the head's mean attention at distance d in this
    sequence, so a key that gets the usual attention for its distance scores 1. -> 3 x [B, K, H]"""
    B, H, L, _ = w_BHQK.shape
    pos_L = torch.arange(L, device=w_BHQK.device)
    cnt_BK = later_BQK.sum(1).clamp_min(1)
    d_QK = (pos_L[:, None] - pos_L[None, :]).clamp_min(0)
    vd_BQD = (pos_L[None, None, :] >= 1) & (pos_L[None, None, :] <= pos_L[None, :, None]) & valid_BL[:, :, None]
    acc, mean, dist = [], [], []
    for h in range(H):
        x_BQK = w_BHQK[:, h].float()
        a_BK = (x_BQK * later_BQK).sum(1)
        base_BD = (by_distance(x_BQK) * vd_BQD).sum(1) / vd_BQD.sum(1).clamp_min(1)
        n_BQK = x_BQK / base_BD[:, d_QK].clamp_min(1e-12)
        acc.append(a_BK); mean.append(a_BK / cnt_BK); dist.append((n_BQK * later_BQK).sum(1) / cnt_BK)
    return tuple(torch.stack(v, -1) for v in (acc, mean, dist))


@torch.no_grad()
def trace_pass(model, input_ids_BL, attention_mask_BL, layers, prompt_len_B, recent=32, chunk=512, heads=False) -> dict:
    """One forward over whole traces -> per position: h [K, B, L, D] (bf16; hidden_states index: 0 = embeddings, i = layer i,
    last = post-norm), next-token entropy [B, L], logprob of the next input token [B, L] (NaN at a row's last valid position),
    and per full-attention layer [B, L, F] (NaN unless attn_implementation="eager"): the query row's attention entropy, its mass
    on the prompt and on the last `recent` keys, the mean attention the position receives from later valid queries, and that mean with each query's weight scaled by the number
    of keys the query sees (attn_received_norm: 1 = the share a uniform query would give; comparable across positions, as H2O's
    accumulated score is not). heads=True: also head_acc / head_mean / head_dist [B, K, F, H] (head_scores)."""
    B, L = input_ids_BL.shape
    pos_L, valid_BL = torch.arange(L, device=input_ids_BL.device), attention_mask_BL.bool()
    later_BQK = (pos_L[None, :, None] > pos_L[None, None, :]) & valid_BL[:, :, None]  # query q after key k
    seen_BQ = valid_BL.cumsum(1)  # keys visible to each query (causal, right padding)
    stats, cap, hstats = {k: [] for k in ("attn_entropy", "attn_prompt", "attn_recent", "attn_received", "attn_received_norm")}, {}, {}

    def attn_hook(m, i, o):
        if o[1] is None:
            return
        w_BQK = o[1].mean(1, dtype=torch.float32)  # mean over heads
        stats["attn_entropy"].append(-(w_BQK * torch.log(w_BQK.clamp_min(1e-30))).sum(-1))
        stats["attn_prompt"].append((w_BQK * (pos_L[None, None, :] < prompt_len_B[:, None, None])).sum(-1))
        stats["attn_recent"].append((w_BQK * ((pos_L[None, :, None] - pos_L[None, None, :]) < recent)).sum(-1))
        stats["attn_received"].append((w_BQK * later_BQK).sum(1) / later_BQK.sum(1).clamp_min(1))
        stats["attn_received_norm"].append((w_BQK * seen_BQ[..., None] * later_BQK).sum(1) / later_BQK.sum(1).clamp_min(1))
        if heads:
            for k, v in zip(("head_acc", "head_mean", "head_dist"), head_scores(o[1], later_BQK, valid_BL)):
                hstats.setdefault(k, []).append(v)

    full = full_attention_layers(model)
    handles = [final_norm(model).register_forward_hook(lambda m, i, o: cap.__setitem__("x_BLD", o))]
    handles += [model.get_decoder().layers[i].self_attn.register_forward_hook(attn_hook) for i in full]
    try:
        out = model(input_ids=input_ids_BL, attention_mask=attention_mask_BL, output_hidden_states=True, logits_to_keep=1, use_cache=False)
    finally:
        for h in handles:
            h.remove()
    x_BLD = cap["x_BLD"]
    ent_BL, lp_BL = torch.empty(B, L, device=x_BLD.device), torch.full((B, L), float("nan"), device=x_BLD.device)
    for s in range(0, L, chunk):
        lp_BCV = torch.log_softmax(model.lm_head(x_BLD[:, s:s + chunk]).float(), -1)
        ent_BL[:, s:s + chunk] = -(lp_BCV.exp() * lp_BCV).sum(-1)
        e = min(s + chunk, L - 1)
        lp_BL[:, s:e] = lp_BCV[:, :e - s].gather(-1, input_ids_BL[:, s + 1:e + 1, None])[..., 0]
    lp_BL[torch.arange(B), attention_mask_BL.sum(1) - 1] = float("nan")
    nan_BLF = torch.full((B, L, len(full)), float("nan"), device=x_BLD.device)
    return {"h": torch.stack([out.hidden_states[i] for i in layers]).to(torch.bfloat16), "entropy": ent_BL, "logprob": lp_BL,
            **{k: torch.stack(v, -1) if v else nan_BLF for k, v in stats.items()}, **{k: torch.stack(v, 2) for k, v in hstats.items()}}
