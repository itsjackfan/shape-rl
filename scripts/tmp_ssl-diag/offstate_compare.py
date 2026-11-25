"""Do two extractions give the same adapter-off cue states? (2026-11-20; placebo check for the SPR-minus-main pairing)
Usage: python offstate_compare.py DIR_A DIR_B"""
import glob, sys
import numpy as np
def load(d):
    Z = [np.load(f, allow_pickle=True) for f in sorted(glob.glob(f"{d}/states_comp_*.npz"))]
    st = {k: np.concatenate([z[k] for z in Z]) for k in ("keys", "ts", "off", "akeys_p", "akeys_g", "aoff")}
    return st
a, b = load(sys.argv[1]), load(sys.argv[2])
ia = {(str(k), int(t)): n for n, (k, t) in enumerate(zip(a["keys"], a["ts"]))}
pairs = np.array([(ia[(str(k), int(t))], n) for n, (k, t) in enumerate(zip(b["keys"], b["ts"])) if (str(k), int(t)) in ia])
xa, xb = a["off"][pairs[:, 0]].astype(np.float32), b["off"][pairs[:, 1]].astype(np.float32)
rel = np.linalg.norm(xa - xb, axis=1) / np.linalg.norm(xa, axis=1)
print("points matched", len(pairs), "of", len(b["keys"]), "| relative difference of off states: median", np.median(rel), "90th", np.percentile(rel, 90), "max", rel.max(), "| exactly equal rows", int((rel == 0).sum()))
ja = {(str(p), int(g)): n for n, (p, g) in enumerate(zip(a["akeys_p"], a["akeys_g"]))}
pr = np.array([(ja[(str(p), int(g))], n) for n, (p, g) in enumerate(zip(b["akeys_p"], b["akeys_g"])) if (str(p), int(g)) in ja])
ra = np.linalg.norm(a["aoff"][pr[:, 0]].astype(np.float32) - b["aoff"][pr[:, 1]].astype(np.float32), axis=1) / np.linalg.norm(a["aoff"][pr[:, 0]].astype(np.float32), axis=1)
print("references matched", len(pr), "| relative difference: median", np.median(ra), "max", ra.max())
