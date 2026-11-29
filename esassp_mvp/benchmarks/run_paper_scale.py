"""Paper-scale run: ONE model on ONE instance with the paper's budget (N = 50, up to 2 h).

usage: python benchmarks/run_paper_scale.py <model: SP|DRO-M|DRO-W> <kind: R|Case|M> <I> <beds: 10,7|5,2> <cost 1|2> <seed> <seconds> [downstream 0|1] [scheduling 0|1] [cap] [version]
Writes benchmarks/paper_scale/<tag>.json (record, rewritten at the end of every call) and <tag>.log (progress, flushed).
One thread per process (HiGHS' MIP is mostly serial).
version "v2" (default) = accelerated C&CG (plan polishing + full MIP start, per-sample DRO-W cuts, adaptive master
gap) with a checkpoint <tag>.ck.pkl: <seconds> is the budget of THIS call (keep it below the harness' 2 h limit) and
calling again resumes; the JSON's time is cumulative.  version "v1" = the first runs (no acceleration, no checkpoint).
"""
import json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from esassp.milp import set_threads
set_threads(1)
from esassp import Params, paper_instance, solve
from esassp.experiment import instance_record, solution_record

model, kind, I, beds, cost, seed, secs = sys.argv[1], sys.argv[2], int(sys.argv[3]), "(" + sys.argv[4] + ")", int(sys.argv[5]), int(sys.argv[6]), float(sys.argv[7])
down = bool(int(sys.argv[8])) if len(sys.argv) > 8 else True
sched = bool(int(sys.argv[9])) if len(sys.argv) > 9 else True
cap = int(sys.argv[10]) if len(sys.argv) > 10 and sys.argv[10] not in ("", "-") else None
ver = sys.argv[11] if len(sys.argv) > 11 else "v2"
tag = f"{kind}{I}_{sys.argv[4].replace(',', '-')}_c{cost}_s{seed}_{model}" + ("" if down else "_nodown") + ("" if sched else "_nosched") + ("" if cap is None else f"_cap{cap}") + ("" if ver == "v1" else f"_{ver}")
out = Path(__file__).resolve().parent / "paper_scale"
logf = open(out / f"{tag}.log", "a")
def log(s):
    logf.write(f"{time.strftime('%H:%M:%S')} {s}\n"); logf.flush()
inst = paper_instance(kind, I, beds=beds, cost=cost, seed=seed)
# seed controls the sampled scenarios (and type counts are deterministic for Case/R); N = 50 as in the paper
acc = {} if ver == "v1" else dict(polish=True, polish_mode="lp", warm_start=True, w_cuts="own", checkpoint=str(out / f"{tag}.ck.pkl"))
if ver == "v1":
    acc = dict(polish=False, w_cuts="all")
if ver in ("v3", "v3-neos"):
    # exact plan values outside the master (master grows only by its own separation, as in the paper's Algorithm 1),
    # no MIP start; UB seeded with the exact values of plans already known (SP, v1, v2 incumbents); LB carried over from
    # paper_scale/init_lb.json (lower bounds of earlier start-free runs on the same instance -- relaxations, so valid)
    import pickle
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from eval_paper_scale import solution_of
    pre = f"{kind}{I}_{sys.argv[4].replace(',', '-')}_c{cost}_s{seed}"
    seeds = []
    for m_ in ("SP", "DRO-M", "DRO-W"):
        f_ = out / f"{pre}_{m_}.json"
        if f_.exists():
            seeds.append(solution_of(paper_instance(kind, I, beds=beds, cost=cost, seed=seed), json.load(open(f_))["run"]))
    for m_ in ("DRO-M", "DRO-W"):
        f_ = out / f"{pre}_{m_}_v2.ck.pkl"
        if f_.exists():
            seeds.append(pickle.load(open(f_, "rb"))["best"])
    # if exact plan values are known (benchmarks/plan_values.py), seed only the best plan: DRO-M values take ~15 min each
    pvf = out / f"plan_values_{model[-1]}.json"
    if pvf.exists() and seeds:
        pv = json.load(open(pvf))
        names = [f"{m_} v1" for m_ in ("SP", "DRO-M", "DRO-W") if (out / f"{pre}_{m_}.json").exists()] + \
                [f"{m_} v2 incumbent" for m_ in ("DRO-M", "DRO-W") if (out / f"{pre}_{m_}_v2.ck.pkl").exists()]
        known = [(pv[nm]["value"], k) for k, nm in enumerate(names) if nm in pv]
        if known:
            seeds = [seeds[min(known)[1]]]
    lbf = out / "init_lb.json"
    init_lb = json.load(open(lbf)).get(f"{pre}_{model}") if lbf.exists() else None
    acc = dict(polish=True, polish_mode="exact", warm_start=False, w_cuts="own", checkpoint=str(out / f"{tag}.ck.pkl"),
               seed_plans=seeds, init_lb=init_lb, polish_window=0.15)
    if ver == "v3-neos":
        acc.update(backend="neos", max_master_mb=15.0, prune_drop=True)
    else:
        acc.update(max_master_mb=40.0, prune_drop=True)       # HiGHS: a 168k-row master found no incumbent in 600 s     # CPLEX masters on NEOS; prune to stay under the 16 MB upload
if ver in ("paper", "paper-neos"):
    # paper-faithful Algorithm 1: UB from the master's own multipliers (step 4.4), all-sample DRO-W cuts, each master
    # solved (near) to optimality (paper: epsilon "could be set to zero"; CPLEX default MIP gap 1e-4), checkpointed
    acc = dict(polish=False, w_cuts="all", checkpoint=str(out / f"{tag}.ck.pkl"))
    if ver == "paper-neos":
        acc["backend"] = "neos"                           # each master solved by CPLEX on NEOS
p = Params(n_scenarios=50, time_limit=secs, master_time=(min(3000.0, secs) if ver in ("paper", "paper-neos") else min(1800.0, secs / 2) if ver == "v3-neos" else min(600.0, secs / 2)), gap=1e-3, master_gap=(1e-4 if ver in ("paper", "paper-neos") else 0.01), threads=1, seed=seed, eps_d=50.0, eps_l=5.0, log=log, solver_log=True, max_new_scenarios=cap, polish_time=(900.0 if ver in ("v3", "v3-neos") else (600.0 if model == "DRO-M" else 300.0)), **acc)
log(f"start {tag}: I={inst.I} B={inst.B} time_limit={secs}")
t = time.time()
res = solve(inst, model, p, downstream=down, scheduling=sched)
rec = dict(tag=tag, model=model, kind=kind, I=I, beds=beds, cost=cost, seed=seed, time_limit=secs, downstream=down, scheduling=sched,
           instance=instance_record(inst), run=solution_record(inst, res), wall=time.time() - t)
(out / f"{tag}.json").write_text(json.dumps(rec))
log(f"done: obj {res.objective:.1f} lb {res.lower_bound:.1f} gap {100 * res.gap:.2f}% status {res.status} {time.time() - t:.0f}s")
