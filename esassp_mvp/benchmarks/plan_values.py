"""Exact DRO-M / DRO-W objective of known R-70 plans (SP, v1 and v2 incumbents), computed outside any master.
usage: python benchmarks/plan_values.py <M|W>   -> benchmarks/paper_scale/plan_values_<kind>.json"""
import json, pickle, sys, time
from pathlib import Path
import numpy as np
root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root)); sys.path.insert(0, str(root / "benchmarks"))
from esassp.milp import set_threads
set_threads(1)
from esassp import Params, paper_instance, sample_scenarios
from esassp.dro import DROMaster, plan_value
from esassp.evaluate import nominal_scenario
from eval_paper_scale import solution_of

kind = sys.argv[1]
ps = root / "benchmarks" / "paper_scale"
inst = paper_instance("R", 70, beds="(10,7)", cost=1, seed=1)
p = Params(n_scenarios=50, gap=1e-3, threads=1, seed=1, eps_d=50.0, eps_l=5.0)
emp = sample_scenarios(inst, 50, np.random.default_rng(1)) if kind == "W" else None
plans = {}
for m in ("SP", "DRO-M", "DRO-W"):
    f = ps / f"R70_10-7_c1_s1_{m}.json"
    if f.exists():
        plans[f"{m} v1"] = solution_of(inst, json.load(open(f))["run"])
for m in ("DRO-M", "DRO-W"):
    f = ps / f"R70_10-7_c1_s1_{m}_v2.ck.pkl"
    if f.exists():
        plans[f"{m} v2 incumbent"] = pickle.load(open(f, "rb"))["best"]
out = {}
for name, sol in plans.items():
    M = DROMaster(inst, p, kind, empirical=emp)
    nom = nominal_scenario(inst); M.add_down_scenario(nom.lc[0], nom.lw[0])
    t = time.time()
    v = plan_value(M, sol, time.time() + 3000)
    out[name] = dict(value=v, scheduled=int((sol.block >= 0).sum()), seconds=time.time() - t)
    print(f"DRO-{kind} value of {name:20s} ({out[name]['scheduled']} surgeries): {v:12.2f}  [{out[name]['seconds']:.0f}s]", flush=True)
    (ps / f"plan_values_{kind}.json").write_text(json.dumps(out, indent=1))
