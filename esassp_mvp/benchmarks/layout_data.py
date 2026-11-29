"""Data for web/layout.html: per-plan OR counts (specialty x day) and out-of-sample bed occupancy per day (R-70, (10,7), Cost 1)."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parent))
from esassp import paper_instance
from esassp.evaluate import evaluate, sample_scenarios
from eval_paper_scale import solution_of

D = Path(__file__).resolve().parent / "paper_scale"
inst = paper_instance("R", 70, beds="(10,7)", cost=1, seed=1)
sc = sample_scenarios(inst, 2000, np.random.default_rng(12345))
out = dict(types=[t.name for t in inst.types], icu_beds=inst.icu_beds.tolist(), ward_beds=inst.ward_beds.tolist(),
           mean_d=[float(next(s.mu_d for s in inst.surgeries if s.type == k)) for k in range(len(inst.types))],
           mean_icu=[float(next(s.mu_c for s in inst.surgeries if s.type == k)) for k in range(len(inst.types))],
           mean_ward=[float(next(s.mu_w for s in inst.surgeries if s.type == k)) for k in range(len(inst.types))],
           K=[next(b.K for b in inst.blocks if b.types[0] == k) for k in range(len(inst.types))], plans={})
for name, f in (("SP", "R70_10-7_c1_s1_SP.json"), ("DRO-M", "R70_10-7_c1_s1_DRO-M_best53.json")):
    _j = json.load(open(D / f)); sol = solution_of(inst, _j.get("run", _j))
    cnt = np.zeros((len(inst.types), 5), int)
    for i in np.where(sol.block >= 0)[0]:
        b = inst.blocks[int(sol.block[i])]; cnt[b.types[0], b.day] += 1
    ev = evaluate(inst, sol, sc)
    out["plans"][name] = dict(counts=cnt.tolist(), scheduled=int(cnt.sum()),
                              icu_mean=ev["icu_need"].mean(0).round(2).tolist(), ward_mean=ev["ward_need"].mean(0).round(2).tolist(),
                              pe_icu=ev["pe_icu"].round(3).tolist(), pe_ward=ev["pe_ward"].round(3).tolist(),
                              overtime_min=float(np.mean(ev["over"])), idle_min=float(np.mean(ev["idle"])), wait_min=float(np.mean(ev["wait"])))
json.dump(out, open(Path(__file__).resolve().parents[1] / "web" / "layout.json", "w"))
print(json.dumps(out)[:1500])
