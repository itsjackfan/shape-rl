"""Shared pieces of the final-state self-prediction study (branch ssl-diag, exploratory; design and gates in STATE.md,
2026-11-11).

The target of a try is the model's own state after it has read its whole response: the output of decoder layer 24 of
the unadapted base model at the response's last token (responses capped at the 8,192-token RL limit). The estimator
trunk is the first 24 decoder layers (the final norm and the LM head are not needed), optionally with low-rank
adapters on every linear layer, so that training changes the hidden states themselves.

Shapes: P = problems, G = tries per problem (8), L = sequence length, D = hidden size, r = adapter rank.
"""
import glob
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from shape_rl.rewards import last_boxed

CAP, G, LAYER, H = 8192, 8, 24, 2560


def norm_answer(text):
    a = last_boxed(text)
    return "<none>" if a is None else a.replace(" ", "").replace("\\dfrac", "\\frac").replace("\\left", "").replace("\\right", "")


def load_tries(D):
    """-> {prompt_id: row} with prompt_ids, sample_ids, sample_rewards, split; and the 272 Monte Carlo problems."""
    df = pd.concat([pd.read_parquet(f, columns=["prompt_id", "split", "prompt_ids", "sample_ids", "sample_rewards"])
                    for f in sorted(glob.glob(f"{D}/rollout/s*.prompts.parquet"))]).drop_duplicates("prompt_id")
    df = df[df.sample_rewards.map(len) == G].set_index("prompt_id")
    mc = list(pd.unique(pd.read_parquet(Path(D) / "index.parquet", columns=["prompt_id"]).prompt_id))
    return df, mc


def pick_problems(df, mc, n_train, seed=0):
    """No selection by outcome or answer: a random subset of the train split, every val-split problem, both without the
    Monte Carlo problems; the test set is the 272 Monte Carlo problems."""
    rest = df[~df.index.isin(mc)]
    tr = rest[rest.split == "train"].sample(frac=1.0, random_state=seed).index[:n_train].tolist()
    return {"train": tr, "val": rest[rest.split == "val"].index.tolist(), "test": list(mc)}


def try_meta(df, pids, tok):
    """Per try, graded at the cap: y (solved), fin (finished with a boxed answer within the cap), L (capped length),
    ans (normalized boxed answer; "<truncated>" over the cap, "<none>" without a box) -> arrays [P, G]."""
    R = np.stack([np.asarray(df.loc[p].sample_rewards) for p in pids])
    Lfull = np.stack([[len(s) for s in df.loc[p].sample_ids] for p in pids])
    ans = np.array([[norm_answer(tok.decode(s)) if len(s) <= CAP and r != -1 else "<truncated>"
                     for s, r in zip(df.loc[p].sample_ids, df.loc[p].sample_rewards)] for p in pids], dtype=object)
    fin = (R != -1) & (Lfull <= CAP) & (ans != "<none>") & (ans != "<truncated>")
    return {"y": ((R == 1) & (Lfull <= CAP)).astype(np.float32), "fin": fin, "L": np.minimum(Lfull, CAP), "ans": ans}


class LoRA(nn.Module):
    """y = W x + (alpha / r) B A x, with A random and B = 0 at the start (the adapted layer starts as the base layer)."""

    def __init__(self, base: nn.Linear, r=16, alpha=32):
        super().__init__()
        self.base, self.scale, self.on = base, alpha / r, True
        self.A = nn.Parameter(torch.randn(r, base.in_features, device=base.weight.device) / base.in_features ** 0.5)
        self.B = nn.Parameter(torch.zeros(base.out_features, r, device=base.weight.device))

    def forward(self, x):
        y = self.base(x)
        return y + ((x.float() @ self.A.T) @ self.B.T * self.scale).to(y.dtype) if self.on else y


def build_trunk(model, adapters=False, r=16):
    """The first LAYER decoder layers with an identity final norm -> the text decoder module; with adapters, every
    nn.Linear inside those layers is wrapped in LoRA (the base weights stay frozen)."""
    dec = model.get_decoder()
    dec.layers = dec.layers[:LAYER]
    dec.norm = nn.Identity()
    for p in model.parameters():
        p.requires_grad_(False)
    loras = []
    if adapters:
        for layer in dec.layers:
            for name, mod in list(layer.named_modules()):
                for cname, child in list(mod.named_children()):
                    if isinstance(child, nn.Linear):
                        lo = LoRA(child, r)
                        setattr(mod, cname, lo)
                        loras.append(lo)
    return dec, loras


def set_adapters(loras, on: bool):
    for lo in loras:
        lo.on = on


def trunk_states(dec, ids, device):
    """Layer-24 output (pre-norm) at every position of one sequence -> [L, D]."""
    out = dec(input_ids=torch.tensor([list(ids)], device=device), use_cache=False)
    return out.last_hidden_state[0]
