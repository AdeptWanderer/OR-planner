"""DRO-M upper bound by local search on the exchangeable R-70 instance (one surgery moved / added / removed per step).
Candidates are screened with a cheap *valid* upper bound: first stage + exact BC table + mu.phi + max_l[Q - l.phi] at the incumbent's
multipliers (any multiplier vector in the box gives an upper bound); a candidate that screens better gets the full stabilised Kelley.
usage: local_search_dro_m.py [secs]"""
import json, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parent))
from esassp import paper_instance, Params
from esassp.dro import _down_kelley
from esassp.evaluate import first_stage_cost
from esassp.exact_dro_m import _KM, bc_tables, plan_from_y, y_of
from esassp.subproblems import down_sub
from eval_paper_scale import solution_of

secs = float(sys.argv[1]) if len(sys.argv) > 1 else 6600
TOP = int(sys.argv[2]) if len(sys.argv) > 2 else 4
D = Path(__file__).resolve().parent / "paper_scale"
inst = paper_instance("R", 70, beds="(10,7)", cost=1, seed=1)
W, starts = bc_tables(inst, Params(), with_starts=True)
nd = 5
bmap = {(b.types[0], b.day): b for b in inst.blocks}
by_t = {}
for i, s in enumerate(inst.surgeries): by_t.setdefault(s.type, []).append(i)
logf = open(D / "R70_10-7_c1_s1_DRO-M_localsearch.log", "a")
def log(s):
    line = time.strftime("%H:%M:%S ") + s; print(line, flush=True); logf.write(line + "\n"); logf.flush()

def counts_of(y): return {(t, d): int(sum(y[i, d] for i in ids)) for t, ids in by_t.items() for d in range(nd)}
def y_from_counts(C):
    y = np.zeros((inst.I, nd))
    for t, ids in by_t.items():
        days = [d for d in range(nd) for _ in range(C[(t, d)])]
        for j, d in zip(ids, days): y[j, d] = 1.0
    return y
def base_value(sol):
    cnt = np.bincount(sol.block[sol.block >= 0], minlength=inst.B)
    return first_stage_cost(inst, sol) + float(sum(W[b][cnt[b]] for b in range(inst.B)))

pool = []
for f in sorted(D.glob("R70_10-7_c1_s1_DRO-M*.ck.pkl")):
    import pickle
    try:
        d = pickle.load(open(f, "rb"))
        pool += [sc for sc, _ in d["pool"]] if "pool" in d else [(lc, lw) for lc, lw, _ in d.get("down", [])]
    except Exception: pass
def full_eval(C, kt=150):
    sol = plan_from_y(inst, y_from_counts(C), starts)
    po, ce = [], []
    v, _ = _down_kelley(_KM(inst, pool), sol, time.time() + kt, pool_out=po, centre_out=ce)
    known = {(a.tobytes(), b.tobytes()) for a, b in pool}
    for (a, b), _ in po:
        if (a.tobytes(), b.tobytes()) not in known: pool.append((a, b)); known.add((a.tobytes(), b.tobytes()))
    return base_value(sol) + v, ce
def screen(C, phi_t, zeta_t):
    y = y_from_counts(C); sol = plan_from_y(inst, y, starts)
    sch = sol.block >= 0
    phi = np.array([phi_t[inst.surgeries[i].type] for i in range(inst.I)]) * sch
    zeta = np.array([zeta_t[inst.surgeries[i].type] for i in range(inst.I)]) * sch
    V, _, _ = down_sub(inst, sol, phi=phi, zeta=zeta)
    return base_value(sol) + float(inst.mu_c @ phi + inst.mu_w @ zeta) + V

t0 = time.time()
_ls = D / "R70_10-7_c1_s1_DRO-M_localsearch.json"
_j = json.load(open(_ls)) if _ls.exists() else json.load(open(D / "R70_10-7_c1_s1_DRO-M_v3.json"))["run"]
start = solution_of(inst, _j)
C = counts_of(y_of(inst, start, nd))
best, ce = full_eval(C, 400)
log(f"start: {sum(C.values())} surg  value {best:.2f}")
best_C = dict(C)
while time.time() - t0 < secs:
    # per-type multipliers from the incumbent (mean over its scheduled patients of the type; 0 if none)
    sch = plan_from_y(inst, y_from_counts(best_C), starts).block >= 0
    phi_t = {t: float(np.mean([ce[0][i] for i in ids if sch[i]])) if any(sch[i] for i in ids) else 0.0 for t, ids in by_t.items()}
    zeta_t = {t: float(np.mean([ce[1][i] for i in ids if sch[i]])) if any(sch[i] for i in ids) else 0.0 for t, ids in by_t.items()}
    moves = []
    for t, ids in by_t.items():
        tot = sum(best_C[(t, d)] for d in range(nd))
        for d1 in range(nd):
            K = bmap[(t, d1)].K
            if tot < len(ids) and best_C[(t, d1)] < K: moves.append(("add", t, None, d1))
            if best_C[(t, d1)] > 0: moves.append(("drop", t, d1, None))
            for d2 in range(nd):
                if d2 != d1 and best_C[(t, d1)] > 0 and best_C[(t, d2)] < bmap[(t, d2)].K: moves.append(("move", t, d1, d2))
    for d in range(nd):                                   # same-day swaps: one surgery of type t1 out, one of type t2 in
        for t1, ids1 in by_t.items():
            if best_C[(t1, d)] == 0: continue
            for t2, ids2 in by_t.items():
                if t2 == t1 or best_C[(t2, d)] >= bmap[(t2, d)].K: continue
                if sum(best_C[(t2, dd)] for dd in range(nd)) >= len(ids2): continue
                moves.append(("swap", (t1, t2), d, d))
    scored = []
    for mv in moves:
        if time.time() - t0 > secs: break
        kind, t, d1, d2 = mv
        C2 = dict(best_C)
        if kind == "swap":
            C2[(t[0], d1)] -= 1; C2[(t[1], d2)] += 1
        else:
            if d1 is not None: C2[(t, d1)] -= 1
            if d2 is not None: C2[(t, d2)] += 1
        scored.append((screen(C2, phi_t, zeta_t), mv, C2))
    scored.sort(key=lambda z: z[0])
    log(f"sweep: {len(scored)} neighbours screened; best screen {scored[0][0]:.2f} ({scored[0][1]}) vs incumbent {best:.2f}")
    improved = False
    distinct, seen_v = [], set()                          # equal screens are usually equivalent plans (e.g. ENT moved between days)
    for z in scored:
        k = round(z[0], 2)
        if k not in seen_v:
            seen_v.add(k); distinct.append(z)
    for sv, mv, C2 in distinct[:TOP]:
        v, ce2 = full_eval(C2)
        log(f"  {mv}: screen {sv:.2f}  exact UB {v:.2f}")
        if v < best - 1e-6:
            best, best_C, ce, improved = v, C2, ce2, True
            plan = plan_from_y(inst, y_from_counts(best_C), starts)
            json.dump(dict(value=best, scheduled=int(sum(best_C.values())),
                           plan=[[int(i), int(plan.block[i]), int(plan.pos[i]), float(plan.start[(int(plan.block[i]), int(plan.pos[i]))])]
                                 for i in range(inst.I) if plan.block[i] >= 0]),
                      open(D / "R70_10-7_c1_s1_DRO-M_localsearch.json", "w"), indent=1)
            log(f"IMPROVED: {sum(best_C.values())} surg  value {best:.2f}")
            break
    if not improved:
        log("local optimum for the screened moves"); break
