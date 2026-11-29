"""Turn finished paper-scale runs (benchmarks/paper_scale/*.json) into one dashboard record (benchmarks/results_papersscale_part0.jsonl)."""
import glob, json, sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from esassp import paper_instance, sample_scenarios
from esassp.experiment import DELTAS, eval_record
from esassp.evaluate import evaluate, rel_tc
sys.path.insert(0, str(root / "benchmarks"))
from eval_paper_scale import solution_of

recs = {}
for f in sorted(glob.glob(str(root / "benchmarks" / "paper_scale" / "R70_10-7_c1_s1_*.json"))):
    r = json.load(open(f))
    if r.get("downstream", True) and r.get("scheduling", True):
        recs[r["tag"].split("s1_")[1]] = r
if not recs:
    sys.exit("no finished runs")
first = next(iter(recs.values()))
inst = paper_instance(first["kind"], first["I"], beds=first["beds"], cost=first["cost"], seed=first["seed"])
inst.name = "R-70 (paper scale)"
scen = {dl: sample_scenarios(inst, 5000, np.random.default_rng(123 + int(dl * 100)), delta=dl) for dl in DELTAS}
# final records: SP (HiGHS, 2 h) and the best DRO plans with exact values (v3 runs; see README "Paper-scale R-70")
names = {"SP": "SP", "DRO-M_v3": "DRO-M", "DRO-W_v3": "DRO-W"}
recs = {k: v for k, v in recs.items() if k in names}
runs, ev, tcs = {}, {}, {}
for k, r in recs.items():
    nm = names.get(k, k)
    run = dict(r["run"]); run["model"] = nm
    runs[nm] = run
    sol = solution_of(inst, run)
    e = eval_record(inst, SimpleNamespace(solution=sol), scen, None)
    tcs[nm] = {d: e[d].pop("_tc") for d in e}
    ev[nm] = e
if "SP" in tcs:
    for nm in ev:
        for dl in ev[nm]:
            ev[nm][dl]["rel_tc_vs_sp"] = rel_tc(tcs["SP"][dl], tcs[nm][dl])
rec = dict(key="R-70-b107-c1-paperscale", instance=json.loads(json.dumps(first["instance"])), runs=runs, eval=ev,
           params=dict(N=50, eps_d=50, eps_l=5, time_limit=6900, gap=1e-3, n_oos=5000), data="paper supplement Appendix G; SP 2 h, DRO best plans after 7.6 h (DRO-M) / 5.6 h (DRO-W), HiGHS 1 thread; gaps open")
rec["instance"]["name"] = "R-70 (paper scale)"
(root / "benchmarks" / "results_papersscale_part0.jsonl").write_text(json.dumps(rec) + "\n")
print("models:", list(runs))
