import glob, json, os, re, ast
root = "/n/netscratch/ydu_lab/Lab/jfan425/shape-rl/outputs/weight"
runs = sorted(d for d in os.listdir(f"{root}/neg-init") if os.path.exists(f"{root}/neg-init/{d}/checkpoint-16") or glob.glob(f"{root}/neg-init/{d}/credits"))
pat = re.compile(r"\{'loss'.*?'epoch': '[^']*'\}")
def metrics(run):
    logs = sorted(glob.glob(f"{root}/slurm/neg-init-{run}-train-*.out"), key=os.path.getmtime)
    rows = []
    for log in logs:
        text = open(log, errors="ignore").read()
        found = [ast.literal_eval(m) for m in pat.findall(text)]
        if len(found) > len(rows): rows = found
    return rows
def credits(run):
    out = {}
    for f in glob.glob(f"{root}/neg-init/{run}/credits/step_*_rank_*.jsonl"):
        step = int(f.split("step_")[1][:5])
        for line in open(f):
            r = json.loads(line); v = {int(k): x for k, x in r["values"].items()}; ends = r["ends"]
            cs = [v[b] - v[a] for a, b in zip(ends, ends[1:]) if a in v and b in v]
            out.setdefault(step, []).append((sum(cs) / len(cs) if cs else 0., r["boxed"], len(ends) - 1, r["reward"]))
    return out
f = lambda x: f"{float(x):.0f}"
print(f"{'run':38s} {'len@1':>6s} {'len@8':>6s} {'len@16':>6s} {'clip@1':>6s} {'clip@16':>7s} {'rew@1':>6s} {'rew@16':>6s} {'ent@1':>6s} {'ent@16':>6s} | {'credit@1':>8s} {'credit@16':>9s} {'boxed@1':>7s} {'boxed@16':>8s}")
for run in runs:
    m = metrics(run)
    if not m: continue
    g = lambda i, k: m[min(i, len(m)) - 1].get(k, "nan")
    c = credits(run)
    def cs(step):
        keys = [k for k in c if k <= step]; rows = c.get(step) or (c[max(keys)] if keys else [])
        if not rows: return "   -   ", "  -  "
        return f"{sum(r[0] for r in rows)/len(rows):+8.3f}", f"{100*sum(r[1] for r in rows)/len(rows):6.0f}%"
    c1, b1 = cs(1); c16, b16 = cs(16)
    print(f"{run:38s} {f(g(1,'completions/mean_length')):>6s} {f(g(8,'completions/mean_length')):>6s} {f(g(16,'completions/mean_length')):>6s} "
          f"{100*float(g(1,'completions/clipped_ratio')):5.1f}% {100*float(g(16,'completions/clipped_ratio')):6.1f}% "
          f"{float(g(1,'reward')):6.3f} {float(g(16,'reward')):6.3f} {float(g(1,'entropy')):6.3f} {float(g(16,'entropy')):6.3f} | {c1:>8s} {c16:>9s} {b1:>7s} {b16:>8s}  ({len(m)} updates)")
