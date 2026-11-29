"""Cost-2 sanity check: evaluate the Cost 1 and Cost 2 R-70 (10,7) SP plans under both cost settings on the SAA sample.

Objective = c_o-proportional part A (first stage + waiting + overtime + idle) + fixed bed part B. Revealed preference: the Cost 2 optimum
(larger weight on A) must have A <= A(Cost 1 plan) and B >= B(Cost 1 plan), up to the solve gaps.
"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parent))
from esassp import paper_instance
from esassp.evaluate import evaluate, sample_scenarios
from eval_paper_scale import solution_of

D = Path(__file__).resolve().parent / "paper_scale"
out = {}
for c in (1, 2):
    inst = paper_instance("R", 70, beds="(10,7)", cost=c, seed=1)
    sc = sample_scenarios(inst, 50, np.random.default_rng(1))
    for pc in (1, 2):
        sol = solution_of(inst, json.load(open(D / f"R70_10-7_c{pc}_s1_SP.json"))["run"])
        ev = evaluate(inst, sol, sc)
        A = ev["first_stage"] + ev["mean_bc"]; B = ev["mean_down"]
        r = dict(scheduled=int(sol.n_scheduled()), total=A + B, A=A, B=B, over_min=float(np.mean(ev["over"])),
                 wait=float(np.mean(ev["wait"])), idle=float(np.mean(ev["idle"])))
        out[f"cost{c} eval / cost{pc} plan"] = r
        print(f"Cost {c} eval, Cost {pc} plan ({r['scheduled']} surg): total {r['total']:.0f}  A {A:.0f}  B {B:.0f}  E[overtime] {r['over_min']:.0f} min  E[wait] {r['wait']:.0f} min  E[idle] {r['idle']:.0f} min")
json.dump(out, open(D / "cost2_check.json", "w"), indent=1)
