import json, os, random
root = "/n/netscratch/ydu_lab/Lab/jfan425/shape-rl/outputs/weight/panel/eval"
def load(run):
    rows = [json.loads(l) for l in open(f"{root}/{run}/step-16/outcomes.jsonl")]
    return {r["prompt_id"]: sum(d["success"] for d in r["draws"]) / len(r["draws"]) for r in rows}
runs = sorted(r for r in os.listdir(root) if os.path.exists(f"{root}/{r}/step-16/outcomes.jsonl"))
base = {s: load(f"grpo-s{s}") for s in (2, 3)}
random.seed(0)
arms = sorted({r.rsplit("-s", 1)[0] for r in runs if not r.startswith("grpo")})
print(f"{'arm':34s} {'s2':>7s} {'s3':>7s} {'mean':>7s}  95% CI (pp vs GRPO, paired by question)")
for arm in arms:
    deltas = {}
    for s in (2, 3):
        run = f"{arm}-s{s}"
        if run in runs:
            a = load(run); deltas[s] = [a[k] - base[s][k] for k in base[s]]
    per = {s: 100 * sum(d) / len(d) for s, d in deltas.items()}
    pooled = [d for s in deltas for d in deltas[s]]
    n = len(pooled); boots = sorted(100 * sum(pooled[random.randrange(n)] for _ in range(n)) / n for _ in range(4000))
    print(f"{arm:34s} {per.get(2, float('nan')):+7.2f} {per.get(3, float('nan')):+7.2f} {100*sum(pooled)/n:+7.2f}  [{boots[100]:+.2f}, {boots[3899]:+.2f}]  (seeds: {sorted(deltas)})")
print(f"\nGRPO baselines: s2 {100*sum(base[2].values())/len(base[2]):.2f}  s3 {100*sum(base[3].values())/len(base[3]):.2f}  (n={len(base[2])} questions, 4 draws)")
