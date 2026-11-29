"""Diagnostic: re-spread the surgeries selected by our best DRO-M plans evenly over each type's Mon-Fri blocks and compute the
exact DRO-M (and DRO-W) value of the result.  Any feasible plan's exact value is a valid upper bound.
usage: python benchmarks/spread_plans.py <M|W>   -> paper_scale/spread_values_<kind>.json"""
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
from esassp.model import Solution
from eval_paper_scale import solution_of
kind = sys.argv[1]
ps = root / "benchmarks" / "paper_scale"
inst = paper_instance("R", 70, beds="(10,7)", cost=1, seed=1)

def spread(selected, starts="mean"):
    """selected: surgery ids to schedule; each type's surgeries go round-robin over its blocks in day order (Mon first)."""
    block = -np.ones(inst.I, int); pos = -np.ones(inst.I, int); start = {}
    by_type = {}
    for i in selected:
        by_type.setdefault(inst.surgeries[i].type, []).append(i)
    for j, ids in by_type.items():
        bl = sorted([b for b in range(inst.B) if j in inst.blocks[b].types], key=lambda b: inst.blocks[b].day)
        fill = {b: [] for b in bl}
        for r, i in enumerate(ids):
            fill[bl[r % len(bl)]].append(i)
        for b, lst in fill.items():
            t = 0.0
            for k, i in enumerate(lst):
                block[i], pos[i] = b, k; start[(b, k)] = min(t, inst.blocks[b].length)
                t += inst.mu_d[i] if starts == "mean" else inst.hi_d[i]
    for b, blk in enumerate(inst.blocks):
        for k in range(blk.K):
            start.setdefault((b, k), 0.0)
    return Solution(block, pos, start)

base = {"DRO-M55": pickle.load(open(ps / "R70_10-7_c1_s1_DRO-M_v2.ck.pkl", "rb"))["best"],
        "DRO-M59": pickle.load(open(ps / "R70_10-7_c1_s1_DRO-M_v3.ck.pkl", "rb"))["best"],
        "SP65": solution_of(inst, json.load(open(ps / "R70_10-7_c1_s1_SP.json"))["run"])}
p = Params(n_scenarios=50, seed=1, eps_d=50.0, eps_l=5.0, threads=1)
emp = sample_scenarios(inst, 50, np.random.default_rng(1)) if kind == "W" else None
out = {}
for name, sol in base.items():
    sel = [int(i) for i in np.where(sol.block >= 0)[0]]
    for st in ("mean",):
        sp = spread(sel, st)
        M = DROMaster(inst, p, kind, empirical=emp)
        nom = nominal_scenario(inst); M.add_down_scenario(nom.lc[0], nom.lw[0])
        t = time.time(); v = plan_value(M, sp, time.time() + 3000)
        key = f"{name} spread ({st} starts)"
        out[key] = dict(value=v, scheduled=len(sel), seconds=time.time() - t, max_per_block=int(max(len(sp.order(b)) for b in range(inst.B))))
        print(f"DRO-{kind} {key:30s} {len(sel)} surg: {v:12.2f}  [{out[key]['seconds']:.0f}s]", flush=True)
        (ps / f"spread_values_{kind}.json").write_text(json.dumps(out, indent=1))
        pickle.dump(sp, open(ps / f"spread_{name}_{kind}.pkl", "wb"))
