"""Exact DRO-M (exchangeable reformulation + Benders on the convex downstream worst case) at paper scale, checkpointed.
usage: run_exact_dro_m.py [kind I beds cost secs kelley_secs]   e.g. R 70 10,7 1 6600 150"""
import json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parent))
from esassp import paper_instance, Params
from esassp.exact_dro_m import solve_exact_dro_m
from eval_paper_scale import solution_of

a = sys.argv[1:] + [None] * 6
kind, I, beds, cost, secs = a[0] or "R", int(a[1] or 70), "(" + (a[2] or "10,7") + ")", int(a[3] or 1), float(a[4] or 6600)
kt = float(a[5] or 900)
D = Path(__file__).resolve().parent / "paper_scale"
tag = f"{kind}{I}_{beds.strip('()').replace(',', '-')}_c{cost}_s1_DRO-M_exact"
inst = paper_instance(kind, I, beds=beds, cost=cost, seed=1)
logf = open(D / f"{tag}.log", "a")
def log(s):
    line = time.strftime("%H:%M:%S ") + s
    print(line, flush=True); logf.write(line + "\n"); logf.flush()
seeds = []
for f in (f"{kind}{I}_{beds.strip('()').replace(',', '-')}_c{cost}_s1_DRO-M_localsearch.json",
          f"{kind}{I}_{beds.strip('()').replace(',', '-')}_c{cost}_s1_DRO-M_v3.json", f"{kind}{I}_{beds.strip('()').replace(',', '-')}_c{cost}_s1_SP.json"):
    if (D / f).exists():
        j = json.load(open(D / f)); seeds.append(solution_of(inst, j.get("run", j)))
import pickle, glob
pool = []
for f in sorted(glob.glob(str(D / f"{kind}{I}_{beds.strip('()').replace(',', '-')}_c{cost}_s1_DRO-M*.ck.pkl"))):
    if "exact" in f: continue
    try: pool += [(lc, lw) for lc, lw, _ in pickle.load(open(f, "rb")).get("down", [])]
    except Exception: pass
log(f"start {tag}: budget {secs:.0f}s, {len(seeds)} seed plans")
r = solve_exact_dro_m(inst, Params(threads=3), time_limit=secs, gap=1e-4, checkpoint=str(D / f"{tag}.ck.pkl"), log=log, seed_plans=seeds, init_pool=pool, kelley_time=kt, master_gap=1e-4, embed_k=80)
b = r["best"]
plan = [[int(i), int(b.block[i]), int(b.pos[i]), float(b.start[(int(b.block[i]), int(b.pos[i]))])] for i in range(inst.I) if b.block[i] >= 0]
json.dump(dict(tag=tag, model="DRO-M", method="exact (exchangeable reformulation + Benders)", lb=r["lb"], ub=r["ub"], gap=r["gap"],
               elapsed=r["elapsed"], run=dict(objective=r["ub"], lb=r["lb"], gap=r["gap"], scheduled=int((b.block >= 0).sum()), plan=plan,
               history=r["hist"]), W=r["W"]), open(D / f"{tag}.json", "w"), indent=1)
log(f"done: LB {r['lb']:.2f} UB {r['ub']:.2f} gap {100 * r['gap']:.3f}%")
