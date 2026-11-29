"""Independent re-check of a DRO-M plan value on R-70: exact BC (per-block moment LP at the plan's start times) + stabilised Kelley on the
LOS multipliers run to tol 1e-6 (dual-bound separation, so the value is a valid upper bound), plus out-of-sample metrics.
usage: verify_dro_m_plan.py plan.json [secs]"""
import json, sys, time, pickle, glob
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parent))
from esassp import paper_instance
from esassp.dro import _down_kelley
from esassp.evaluate import evaluate, first_stage_cost, sample_scenarios
from esassp.exact_dro_m import _KM
from esassp.moment import wc_bc_mean
from eval_paper_scale import solution_of

f, secs = Path(sys.argv[1]), float(sys.argv[2]) if len(sys.argv) > 2 else 1800
D = Path(__file__).resolve().parent / "paper_scale"
inst = paper_instance("R", 70, beds="(10,7)", cost=1, seed=1)
j = json.load(open(f)); sol = solution_of(inst, j.get("run", j))
pool = []
for ck in sorted(D.glob("R70_10-7_c1_s1_DRO-M*.ck.pkl")):
    d = pickle.load(open(ck, "rb"))
    pool += [sc for sc, _ in d["pool"]] if "pool" in d else [(lc, lw) for lc, lw, _ in d.get("down", [])]
t = time.time()
fs = first_stage_cost(inst, sol); bc = wc_bc_mean(inst, sol, c_w=inst.costs.w)
dn, _ = _down_kelley(_KM(inst, pool), sol, time.time() + secs, tol=1e-6)
out = dict(plan=str(f.name), scheduled=int(sol.n_scheduled()), first_stage=fs, bc_worst=bc, down_worst=dn, value=fs + bc + dn,
           seconds=time.time() - t)
ev = {}
for delta in (0.0, 0.5):
    sc = sample_scenarios(inst, 10000, np.random.default_rng(777), delta=delta)
    e = evaluate(inst, sol, sc)
    ev[str(delta)] = dict(mean_total=e["mean_total"], pe_icu=float(np.mean(e["pe_icu"])), pe_ward=float(np.mean(e["pe_ward"])),
                          overtime=float(np.mean(e["over"])), idle=float(np.mean(e["idle"])), wait=float(np.mean(e["wait"])))
out["out_of_sample"] = ev
cnt = np.zeros((len(inst.types), 5), int)
for i in np.where(sol.block >= 0)[0]:
    b = inst.blocks[int(sol.block[i])]; cnt[b.types[0], b.day] += 1
out["counts"] = {inst.types[k].name: cnt[k].tolist() for k in range(len(inst.types))}
json.dump(out, open(D / (f.stem + "_verified.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
