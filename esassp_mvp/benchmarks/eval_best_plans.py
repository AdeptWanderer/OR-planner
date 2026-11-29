"""Out-of-sample evaluation (N' = 10 000, Δ ∈ {0, 0.2, 0.5}) of the best R-70 plans known so far: SP, the DRO-M incumbents
(55- and current v3 plan) and the DRO-W incumbent, with their exact DRO values.  -> paper_scale/best_plans_eval_R70.json"""
import json, pickle, sys
from pathlib import Path
import numpy as np
root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root)); sys.path.insert(0, str(root / "benchmarks"))
from esassp import paper_instance, sample_scenarios, evaluate
from esassp.evaluate import rel_tc
from eval_paper_scale import solution_of
ps = root / "benchmarks" / "paper_scale"
inst = paper_instance("R", 70, beds="(10,7)", cost=1, seed=1)
plans = {"SP (65)": solution_of(inst, json.load(open(ps / "R70_10-7_c1_s1_SP.json"))["run"]),
         "DRO-M v2 incumbent": pickle.load(open(ps / "R70_10-7_c1_s1_DRO-M_v2.ck.pkl", "rb"))["best"],
         "DRO-M v3 incumbent": pickle.load(open(ps / "R70_10-7_c1_s1_DRO-M_v3.ck.pkl", "rb"))["best"],
         "DRO-W v3 incumbent": pickle.load(open(ps / "R70_10-7_c1_s1_DRO-W_v3.ck.pkl", "rb"))["best"]}
out = {}
sp_tc = None
for name, sol in plans.items():
    row = dict(scheduled=int((sol.block >= 0).sum()))
    for dl in (0.0, 0.2, 0.5):
        ev = evaluate(inst, sol, sample_scenarios(inst, 10000, np.random.default_rng(777), delta=dl))
        row[f"d{dl}"] = dict(mean_total=float(ev["mean_total"]), q90=float(ev["q90_total"]),
                            pe_icu=float(np.mean(ev["pe_icu"])), pe_ward=float(np.mean(ev["pe_ward"])),
                            me_icu=float(np.mean(ev["me_icu"])), me_ward=float(np.mean(ev["me_ward"])),
                            wait=float(np.mean(ev["wait"])), over=float(np.mean(ev["over"])), idle=float(np.mean(ev["idle"])))
        if dl == 0.0:
            tc = np.asarray(ev["total"])
            if name.startswith("SP"):
                sp_tc = tc
            row["reltc_vs_sp"] = None if sp_tc is None else float(rel_tc(sp_tc, tc))
    out[name] = row
    d0, d5 = row["d0.0"], row["d0.5"]
    print(f"{name:20s} {row['scheduled']:3d} surg | mean {d0['mean_total']:9.0f} / Δ.5 {d5['mean_total']:9.0f} | "
          f"PE icu {d0['pe_icu']:.3f} ward {d0['pe_ward']:.3f} (Δ.5: {d5['pe_icu']:.3f}/{d5['pe_ward']:.3f}) | wait {d0['wait']:6.1f} over {d0['over']:5.1f}"
          + ("" if row.get("reltc_vs_sp") is None else f" | RelTC vs SP {row['reltc_vs_sp']:.3f}"), flush=True)
(ps / "best_plans_eval_R70.json").write_text(json.dumps(out, indent=1))
