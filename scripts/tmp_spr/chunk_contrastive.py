"""chunkattr-adv-probe: contrastive chunk encoder. Each paragraph chunk (its token ids, first MAX_TOK) -> frozen Qwen input
embeddings -> small trainable transformer -> mean pool -> L2-normalised z. Loss: supervised InfoNCE (SupCon: the positives of an
anchor are the other chunks of its class in the batch, temperature TAU), class-balanced batches. Labels from
spr-compile/adv_probe_labels.parquet (adv_probe.py): 0 negative / 1 neutral / 2 positive causal advantage.
Held-out test = 20% of prompts. Each epoch: a logistic readout fit on train z, scored on test z (balanced accuracy, one-vs-rest
AUROC per class, positive-vs-rest AUROC), plus 10-NN accuracy. Baseline: the same readout on the mean frozen embedding.
  python scripts/tmp_spr/chunk_contrastive.py            (GPU; ~minutes)
  python scripts/tmp_spr/chunk_contrastive.py --smoke    (tiny model, random chunks: checks the loop)
--input states: instead of the chunk's tokens, the frozen last-layer state before the chunk (after r_{a-1}) and after its last
token (r_{a+w-1}), from an entropy run with states=true (--adv, --states; scripts/tmp_spr/chunkdata.py); encoder = MLP on [before, end, end - before]. Chunks that
open the response (a = 0) are left out (the state before them is not stored). Baseline: the readout on raw [before, end].
Shapes: B batch, L tokens per chunk, E embedding size of the LM, D model width, Z output size."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

p = argparse.ArgumentParser()
p.add_argument("--smoke", action="store_true")
p.add_argument("--epochs", type=int, default=20)
p.add_argument("--steps", type=int, default=200)          # steps per epoch
p.add_argument("--per_class", type=int, default=64)       # batch = 3 * per_class
p.add_argument("--tau", type=float, default=0.1)
p.add_argument("--lr", type=float, default=3e-4)
p.add_argument("--wd", type=float, default=0.01)
p.add_argument("--max_tok", type=int, default=256)
p.add_argument("--input", choices=["tokens", "states"], default="tokens")
p.add_argument("--adv", default="chunkattr-causal-advantage/paragraphs-all")
p.add_argument("--states", default="chunkattr-adv-probe/all-mixed")
p.add_argument("--tag", default="all-mixed")
p.add_argument("--export", default="")  # states mode: save the validation-selected encoder + readout here (advantage.ChunkEncoder)
args = p.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
ROOT = Path("/n/netscratch/ydu_lab/Lab/jfan425/shape-rl/outputs/spr")
MODEL = "trl-internal-testing/tiny-Qwen3_5MoeForConditionalGeneration-3.6" if args.smoke else "Qwen/Qwen3.5-4B"
torch.manual_seed(0)


def embed_table(path) -> torch.Tensor:
    """The LM's input embedding matrix [V, E], read from its safetensors shards only."""
    try:
        idx = json.load(open(hf_hub_download(path, "model.safetensors.index.json")))["weight_map"]
    except Exception:
        idx = None
    if idx:
        key = next(k for k in idx if k.endswith("embed_tokens.weight"))
        f = hf_hub_download(path, idx[key])
    else:
        f = hf_hub_download(path, "model.safetensors")
        with safe_open(f, "pt") as st:
            key = next(k for k in st.keys() if k.endswith("embed_tokens.weight"))
    with safe_open(f, "pt") as st:
        return st.get_tensor(key).float()


def chunks():
    """-> token-id lists, labels, prompt ids of the labelled paragraph chunks."""
    if args.smoke:
        rng = np.random.default_rng(0)
        n = 600
        y = rng.integers(0, 3, n)
        toks = [list(rng.integers(0, 50, rng.integers(5, 40)) + 50 * y_) for y_ in y]  # class-dependent ids: learnable
        if args.input == "states":
            toks = (rng.normal(size=(n, 32)) + np.eye(3, 32)[y] * 2).astype(np.float32)  # class-shifted states
        return toks, y, rng.integers(0, 60, n).astype(str)
    if args.input == "states":  # labels and states from the shared loader (any advantage run / states run)
        import sys

        sys.path.insert(0, "scripts/tmp_spr")
        from chunkdata import load

        C, hb, he, _ = load(args.adv, args.states)
        m = C.y_cur.values >= 0
        return np.c_[hb, he][m], C.y_cur.values[m], C.prompt_id.values[m]
    from omegaconf import OmegaConf
    from transformers import AutoTokenizer

    from shape_rl.attr import cut_before_box
    from shape_rl.belief import load_traces

    C = pd.read_parquet(ROOT / "spr-compile" / "adv_probe_labels.parquet")
    cfg = OmegaConf.load(ROOT / "chunkattr-causal-advantage" / "paragraphs" / "config.yaml")
    tok = AutoTokenizer.from_pretrained(MODEL)
    tr = {t.trace_id: cut_before_box(tok, t.ids) for t in load_traces(OmegaConf.merge(cfg, {"shard": 0, "num_shards": 1}), cfg.attr).itertuples()}
    if args.input == "tokens":
        return [tr[t][a:a + w] for t, a, w in zip(C.trace_id, C.a, C.w)], C.y.values, C.prompt_id.values


class StateEncoder(torch.nn.Module):
    def __init__(self, D2, Z=256):
        super().__init__()
        self.net = torch.nn.Sequential(torch.nn.Linear(D2 // 2 * 3, 1024), torch.nn.GELU(), torch.nn.Dropout(0.1), torch.nn.Linear(1024, Z))

    def forward(self, x_BD2):
        h0, h1 = x_BD2.chunk(2, -1)
        return F.normalize(self.net(torch.cat([h0, h1, h1 - h0], -1)), dim=-1)


class Encoder(torch.nn.Module):
    def __init__(self, emb_VE, D=384, Z=256, layers=2):
        super().__init__()
        self.emb = torch.nn.Embedding.from_pretrained(emb_VE, freeze=True)
        self.inp = torch.nn.Linear(emb_VE.shape[1], D)
        self.pos = torch.nn.Parameter(torch.zeros(args.max_tok, D))
        self.tf = torch.nn.TransformerEncoder(torch.nn.TransformerEncoderLayer(D, 4, 4 * D, 0.1, batch_first=True, norm_first=True), layers)
        self.out = torch.nn.Linear(D, Z)

    def forward(self, ids_BL, mask_BL):
        x_BLD = self.inp(self.emb(ids_BL)) + self.pos[:ids_BL.shape[1]]
        x_BLD = self.tf(x_BLD, src_key_padding_mask=~mask_BL)
        m_BL1 = mask_BL[..., None].float()
        return F.normalize(self.out((x_BLD * m_BL1).sum(1) / m_BL1.sum(1)), dim=-1)


def supcon(z_BZ, y_B, tau):
    """Supervised InfoNCE: mean over each anchor's same-class others of -log softmax over all other batch items."""
    s_BB = z_BZ @ z_BZ.T / tau
    eye = torch.eye(len(y_B), dtype=torch.bool, device=z_BZ.device)
    s_BB = s_BB.masked_fill(eye, float("-inf"))
    pos_BB = (y_B[:, None] == y_B[None, :]) & ~eye
    lp_BB = s_BB.log_softmax(1)
    return -(lp_BB.masked_fill(~pos_BB, 0).sum(1) / pos_BB.sum(1).clamp_min(1)).mean()


def batch(idx, toks):
    if args.input == "states":
        return (torch.tensor(toks[idx], device=dev),)
    L = min(args.max_tok, max(len(toks[i]) for i in idx))
    ids_BL, mask_BL = torch.zeros(len(idx), L, dtype=torch.long), torch.zeros(len(idx), L, dtype=torch.bool)
    for b, i in enumerate(idx):
        t = toks[i][:L]
        ids_BL[b, :len(t)], mask_BL[b, :len(t)] = torch.tensor(t), True
    return ids_BL.to(dev), mask_BL.to(dev)


@torch.no_grad()
def encode(f, idx, toks, bs=256):
    f.eval()
    out = torch.cat([f(*batch(idx[k:k + bs], toks)) for k in range(0, len(idx), bs)]).cpu().numpy()
    f.train()
    return out


def readout(Ztr, ytr, Zte, yte):
    sc = StandardScaler().fit(Ztr)
    P = LogisticRegression(max_iter=3000, class_weight="balanced").fit(sc.transform(Ztr), ytr).predict_proba(sc.transform(Zte))
    auc = {c: float(roc_auc_score(yte == k, P[:, k])) for k, c in enumerate(["negative", "neutral", "positive"])}
    knn = KNeighborsClassifier(10).fit(Ztr, ytr).predict(Zte)
    return {"balanced_accuracy": float(balanced_accuracy_score(yte, P.argmax(1))), "macro_auroc": float(np.mean(list(auc.values()))),
            **{f"auroc_{c}": v for c, v in auc.items()}, "knn10_balanced_accuracy": float(balanced_accuracy_score(yte, knn))}


toks, y, grp = chunks()
tr_i, te_i = next(GroupShuffleSplit(1, test_size=0.2, random_state=0).split(y, y, grp))
fi, vi = next(GroupShuffleSplit(1, test_size=0.15, random_state=1).split(tr_i, y[tr_i], grp[tr_i]))
fit_i, val_i = tr_i[fi], tr_i[vi]  # the encoder trains on fit_i; the best epoch is chosen on val_i; te_i is reported
print(f"chunks {len(y)} (train {len(tr_i)}, test {len(te_i)}); test classes {np.bincount(y[te_i], minlength=3).tolist()}", flush=True)
if args.input == "states":
    X_mu, X_sd = toks[tr_i].mean(0), toks[tr_i].std(0) + 1e-6
    toks = (toks - X_mu) / X_sd
    f = StateEncoder(toks.shape[1]).to(dev)
    R = {"baseline_raw_states": readout(toks[tr_i], y[tr_i], toks[te_i], y[te_i]), "epochs": []}
    print("baseline (raw states before + end):", json.dumps(R["baseline_raw_states"]), flush=True)
else:
    emb = embed_table(MODEL)
    f = Encoder(emb).to(dev)
    bag = lambda idx: np.stack([emb[torch.tensor(toks[i][:args.max_tok])].mean(0).numpy() for i in idx])
    R = {"baseline_mean_frozen_embedding": readout(bag(tr_i), y[tr_i], bag(te_i), y[te_i]), "epochs": []}
    print("baseline (mean frozen embedding):", json.dumps(R["baseline_mean_frozen_embedding"]), flush=True)
opt = torch.optim.AdamW([q for q in f.parameters() if q.requires_grad], lr=args.lr, weight_decay=args.wd)
by = [fit_i[y[fit_i] == k] for k in range(3)]
rng = np.random.default_rng(0)
for ep in range(args.epochs):
    tot = 0.0
    for _ in range(args.steps):
        idx = np.concatenate([rng.choice(c, args.per_class, replace=len(c) < args.per_class) for c in by])
        loss = supcon(f(*batch(idx, toks)), torch.tensor(y[idx], device=dev), args.tau)
        opt.zero_grad(); loss.backward(); opt.step()
        tot += loss.item()
    zf = encode(f, fit_i, toks)
    m = readout(zf, y[fit_i], encode(f, te_i, toks), y[te_i])
    mv = readout(zf, y[fit_i], encode(f, val_i, toks), y[val_i])
    R["epochs"].append({"epoch": ep + 1, "train_loss": tot / args.steps, **m, "val": mv})
    if mv["macro_auroc"] >= max(e["val"]["macro_auroc"] for e in R["epochs"]):
        best_state = {k: v.detach().cpu().clone() for k, v in f.state_dict().items()}
    print(f"epoch {ep + 1}: loss {tot / args.steps:.4f} | test balanced acc {m['balanced_accuracy']:.3f} macro AUROC {m['macro_auroc']:.3f} "
          f"(neg {m['auroc_negative']:.3f} neu {m['auroc_neutral']:.3f} pos {m['auroc_positive']:.3f}) | 10-NN bal acc {m['knn10_balanced_accuracy']:.3f}", flush=True)
best = max(R["epochs"], key=lambda e: e["val"]["macro_auroc"])
R["selected"] = {"epoch": best["epoch"], "test": {k: v for k, v in best.items() if k not in ("val", "epoch", "train_loss")}, "val": best["val"]}
print(f"selected epoch {best['epoch']} by validation: test macro AUROC {best['macro_auroc']:.3f} (neg {best['auroc_negative']:.3f} "
      f"neu {best['auroc_neutral']:.3f} pos {best['auroc_positive']:.3f}) balanced acc {best['balanced_accuracy']:.3f}", flush=True)
if args.export and args.input == "states":
    f.load_state_dict(best_state)
    zf = encode(f, fit_i, toks)
    sc = StandardScaler().fit(zf)
    lr_ = LogisticRegression(max_iter=3000, class_weight="balanced").fit(sc.transform(zf), y[fit_i])
    torch.save({"mu": torch.tensor(X_mu), "sd": torch.tensor(X_sd), "net": {k[4:]: v for k, v in best_state.items()},
                "sc_mean": torch.tensor(sc.mean_), "sc_scale": torch.tensor(sc.scale_), "coef": torch.tensor(lr_.coef_),
                "intercept": torch.tensor(lr_.intercept_), "epoch": best["epoch"], "test": R["selected"]["test"]}, args.export)
    print(f"exported the epoch-{best['epoch']} encoder to {args.export}", flush=True)
if not args.smoke:
    (ROOT / "spr-compile" / f"chunk_contrastive_{args.input}_{args.tag}_lr{args.lr}.json").write_text(json.dumps(R, indent=1))
