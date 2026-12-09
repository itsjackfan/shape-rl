import json, os, random
root = "/n/netscratch/ydu_lab/Lab/jfan425/shape-rl/outputs/weight/panel/aime_eval"
def load(name):
    rows = [json.loads(l) for l in open(f"{root}/{name}/outcomes.jsonl")]
    return {r["prompt_id"]: sum(d["success"] for d in r["draws"]) / len(r["draws"]) for r in rows}
done = sorted(n for n in os.listdir(root) if os.path.exists(f"{root}/{n}/outcomes.jsonl"))
random.seed(0)
def ci(vals):
    n = len(vals); boots = sorted(100 * sum(vals[random.randrange(n)] for _ in range(n)) / n for _ in range(4000))
    return 100 * sum(vals) / n, boots[100], boots[3899]
res = {n: load(n) for n in done}
print(f"{'model':14s} {'success':>8s}  95% CI (question bootstrap)      vs grpo-16 (paired)")
for n in done:
    m, lo, hi = ci(list(res[n].values()))
    line = f"{n:14s} {m:7.2f}%  [{lo:.2f}, {hi:.2f}]"
    if "grpo-16" in res and n != "grpo-16":
        d, dlo, dhi = ci([res[n][k] - res["grpo-16"][k] for k in res["grpo-16"]])
        line += f"   {d:+.2f} pp [{dlo:+.2f}, {dhi:+.2f}]"
    print(line)
