"""Exact DRO-M solver for instances with *exchangeable* surgeries: single-type blocks and identical surgeries within a type
(the paper's R and Case instances).  An exact reformulation, not the paper's Algorithm 1.

Why it is exact
* The DRO-M ambiguity set only fixes per-surgery means and supports, so the worst case separates: BC by block, downstream
  on its own (the master's dual terms already rely on this).
* With identical surgeries, a block's worst-case BC cost, minimised over its start times, depends only on the count n it
  holds: W[b][n].  It is computed exactly as a small LP over all 2^n box vertices (Q^BC is convex in d, so vertex
  supports suffice).
* The downstream worst case Down(y) = sup_P E_P[Q^down(y, l)] is a sup of functions convex in the patient-day
  incidence y, hence convex.  For a plan y^k with worst-case distribution P^k (matching *every* patient's mean, scheduled
  or not), h(y) = E_{P^k}[Q(y, l)] <= Down(y), and h is convex, so h(y^k) + g.(y - y^k) <= Down(y) for every y:
  a globally valid Benders cut.
"""
from __future__ import annotations

import dataclasses
import itertools
import time
from typing import Dict, List, Optional, Tuple

import numpy as np

from .dro import DROMaster
from .milp import INF, Model
from .model import Block, Instance, Solution
from .result import Params


def check_exchangeable(inst: Instance) -> None:
    for b in inst.blocks:
        if len(b.types) != 1:
            raise ValueError("exact DRO-M needs single-type blocks")
    keys = ("mu_d", "lo_d", "hi_d", "mu_c", "lo_c", "hi_c", "mu_w", "lo_w", "hi_w", "priority")
    by_t: Dict[int, tuple] = {}
    for s in inst.surgeries:
        v = tuple(getattr(s, k) for k in keys)
        if by_t.setdefault(s.type, v) != v:
            raise ValueError("exact DRO-M needs identical surgeries within a type")
    seen = set()
    for b in inst.blocks:
        if (b.types[0], b.day) in seen:
            raise ValueError("exact DRO-M needs at most one block per (type, day)")
        seen.add((b.types[0], b.day))


def block_table(inst: Instance, b: int, params: Params = Params()) -> Tuple[List[float], List[List[float]]]:
    """W[n], n = 0..min(K_b, #surgeries of the type): exact min over start times of the worst-case (mean-support) BC cost
    of block b holding n of its surgeries.  One-block DRO-M master with all 2^n duration vertices, x fixed, s free."""
    blk = inst.blocks[b]
    t = blk.types[0]
    proto = next(s for s in inst.surgeries if s.type == t)
    n_t = sum(1 for s in inst.surgeries if s.type == t)
    out = [inst.costs.g * blk.length]                    # empty block: idle for the whole block
    starts: List[List[float]] = [[]]
    p = dataclasses.replace(params, symmetry=False, multicut=True, log=None, solver_log=False)
    for n in range(1, min(blk.K, n_t) + 1):
        sub = dataclasses.replace(inst, surgeries=[dataclasses.replace(proto, id=j) for j in range(n)],
                                  blocks=[dataclasses.replace(blk, id=0, day=0)])
        M = DROMaster(sub, p, "M", downstream=False, scheduling=True)
        for v in itertools.product((proto.lo_d, proto.hi_d), repeat=n):
            M.add_bc_scenario(np.array(v, float))
        bd = {}
        for (i, bb, k), j in M.fs.x.items():
            bd[j] = (1.0, 1.0) if k == i else (0.0, 0.0)
        for i in range(n):
            bd[M.fs.xp[i]] = (0.0, 0.0)
        res = M.m.solve(time_limit=600, gap=1e-9, threads=1, bounds=bd)
        if not res.ok:
            raise RuntimeError(f"W table LP failed for block {b}, n={n}: {res.status}")
        fs_cost = n * inst.first_stage_cost(0 if proto.id is None else proto.id, False)
        out.append(float(res.obj) - fs_cost)
        starts.append([float(res.x[M.fs.s[(0, k)]]) for k in range(n)])
    return out, starts


def bc_tables(inst: Instance, params: Params = Params(), with_starts: bool = False):
    cache: Dict[Tuple[int, int, float], tuple] = {}
    tabs, sts = [], []
    for b, blk in enumerate(inst.blocks):
        key = (blk.types[0], blk.K, blk.length)
        if key not in cache:
            cache[key] = block_table(inst, b, params)
        tabs.append(cache[key][0]); sts.append(cache[key][1])
    return (tabs, sts) if with_starts else tabs


# --------------------------------------------------------------------------- downstream: distributions and cuts
class Dist:
    """A finite joint LOS distribution over *all* I patients (weights w, ICU lc (S, I), ward lw (S, I)) whose marginal
    means equal mu_c / mu_w up to ``mean_err`` (absorbed by the factor ``scale`` = 1 - theta, see ``from_pool``)."""

    def __init__(self, w, lc, lw, scale=1.0, tag=""):
        self.w, self.lc, self.lw, self.scale, self.tag = np.asarray(w, float), np.asarray(lc, int), np.asarray(lw, int), \
            float(scale), tag


def _two_point(mu: float, lo: int, hi: int, mode: str) -> Tuple[int, int, float]:
    """(a, b, P[b]) with a <= mu <= b on the integer support [lo, hi] and mean mu."""
    if mode == "ends":
        a, b = lo, hi
    else:
        a, b = int(np.floor(mu)), int(np.ceil(mu))
    if b == a:
        return a, a, 0.0
    return a, b, float((mu - a) / (b - a))


def complete(inst: Instance, sched: np.ndarray, w, lc, lw, mode: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extend a distribution of the scheduled patients' LOS to all patients: every unscheduled patient gets the two-point
    marginal with its exact mean, all of them coupled comonotonically through one uniform U (any coupling is valid)."""
    un = np.where(~sched)[0]
    if len(un) == 0:
        return np.asarray(w, float), np.asarray(lc, int), np.asarray(lw, int)
    parts = []
    for i in un:
        s = inst.surgeries[i]
        parts.append(("c", i) + _two_point(s.mu_c, s.lo_c, s.hi_c, mode))
        parts.append(("w", i) + _two_point(s.mu_w, s.lo_w, s.hi_w, mode))
    cuts = sorted({0.0, 1.0} | {1.0 - q for *_, q in parts})      # value b iff U >= 1 - q
    W, LC, LW = [], [], []
    lc = np.asarray(lc, int); lw = np.asarray(lw, int); w = np.asarray(w, float)
    for u0, u1 in zip(cuts[:-1], cuts[1:]):
        if u1 - u0 <= 1e-15:
            continue
        um = 0.5 * (u0 + u1)
        c2 = lc.copy(); w2 = lw.copy()
        for kind, i, a, b, q in parts:
            v = b if um >= 1.0 - q else a
            (c2 if kind == "c" else w2)[:, i] = v
        W.append(w * (u1 - u0)); LC.append(c2); LW.append(w2)
    return np.concatenate(W), np.concatenate(LC), np.concatenate(LW)


def day_of(inst: Instance) -> np.ndarray:
    return np.array([b.day for b in inst.blocks], int)


def cut_at(inst: Instance, D: Dist, y: np.ndarray, tie: str) -> Tuple[float, np.ndarray]:
    """h(y) = scale * E_D[Q^down(y, l)] and a subgradient g (I, nd) w.r.t. the patient-day incidence y (I, nd), days 0..nd-1.
    tie "lo": s_t = 1{occ > cap}; "hi": s_t = 1{occ >= cap} -- both valid subgradients of the convex h."""
    c, T = inst.costs, inst.T
    nd = y.shape[1]
    S = len(D.w)
    ts = np.arange(T)
    # a_icu[s, i, d, t] would be big; build occupancy and gradient per day instead
    occ_c = np.zeros((S, T)); occ_w = np.zeros((S, T))
    A_c = []; A_w = []
    for d in range(nd):
        ac = (ts[None, None, :] >= d) & (ts[None, None, :] < d + D.lc[:, :, None])                    # (S, I, T)
        aw = (ts[None, None, :] >= d + D.lc[:, :, None]) & (ts[None, None, :] < d + D.lc[:, :, None] + D.lw[:, :, None])
        A_c.append(ac); A_w.append(aw)
        occ_c += np.einsum("i,sit->st", y[:, d], ac); occ_w += np.einsum("i,sit->st", y[:, d], aw)
    ex_c = occ_c - inst.icu_beds[None, :]; ex_w = occ_w - inst.ward_beds[None, :]
    q = c.c_icu * np.maximum(ex_c, 0).sum(1) + c.c_ward * np.maximum(ex_w, 0).sum(1)
    pen = mean_penalty(inst, D)                                                     # (I,) <= 0
    sig = y.sum(1)
    h = D.scale * (float(D.w @ q) + float(pen @ sig))
    if tie == "lo":
        sc = (ex_c > 1e-9).astype(float); sw = (ex_w > 1e-9).astype(float)
    else:
        sc = (ex_c > -1e-9).astype(float); sw = (ex_w > -1e-9).astype(float)
    g = np.zeros((inst.I, nd))
    for d in range(nd):
        g[:, d] = D.scale * (c.c_icu * np.einsum("s,st,sit->i", D.w, sc, A_c[d]) + c.c_ward * np.einsum("s,st,sit->i", D.w, sw, A_w[d])
                             + pen)
    return h, g


def mean_penalty(inst: Instance, D: Dist) -> np.ndarray:
    """The multiplier bounds of the DRO-M dual (phi in [-c_ward, c_icu + c_ward], zeta in [0, c_ward], Prop. 5) turn the
    mean constraints into priced ones: for a scheduled patient, E[l^c] above mu_c costs c_icu + c_ward per day, below
    costs c_ward; E[l^w] above mu_w costs c_ward, below is free.  So the *bounded* worst case (the value our master,
    C&CG and Kelley all compute) is  sup_P  E_P[Q(y, l)] + sum_i sigma_i(y) pen_i(P),  and for a fixed P that is convex
    in y.  Returns pen (I,)."""
    c = inst.costs
    mc = D.w @ D.lc; mw = D.w @ D.lw
    dc = mc - inst.mu_c; dw = mw - inst.mu_w
    return -(np.where(dc > 0, (c.c_icu + c.c_ward) * dc, c.c_ward * (-dc)) + np.where(dw > 0, c.c_ward * dw, 0.0))


def dist_from_pool(inst: Instance, sched: np.ndarray, pool: List[Tuple[Tuple[np.ndarray, np.ndarray], float]],
                   modes=("round", "ends")) -> Tuple[List[Dist], float]:
    """Primal moment LP over the LOS scenario pool for the scheduled patients:  max sum_r p_r Q_r  s.t.  sum p = 1,
    sum_r p_r l^r_i = mu_i (ICU and ward, scheduled i), p >= 0 -- elastic, so it is always feasible.  Any residual mean
    error e is repaired by mixing with a point Z: P' = (1 - th) P + th Z has exact means once Z = m + e / th lies in the
    support, and since Q >= 0, E_P'[Q] >= (1 - th) E_P[Q]; hence scale = 1 - th.  Returns (completed distributions, LP value)."""
    idx = np.where(sched)[0]
    mc, mw = inst.mu_c[idx], inst.mu_w[idx]
    R = len(pool)
    LC = np.array([sc[0][idx] for sc, _ in pool], float); LW = np.array([sc[1][idx] for sc, _ in pool], float)
    Q = np.array([q for _, q in pool], float)
    m = Model()
    P = [m.var(0.0, 1.0, -float(Q[r])) for r in range(R)]
    c = inst.costs
    m.add({j: 1.0 for j in P}, 1.0, 1.0)
    for k in range(len(idx)):
        for arr, mu, up, dn in ((LC, mc, c.c_icu + c.c_ward, c.c_ward), (LW, mw, c.c_ward, 0.0)):
            eu = m.var(0.0, INF, up); ed = m.var(0.0, INF, dn)       # mean - mu = eu - ed, priced as the bounded dual
            t = {P[r]: float(arr[r, k]) for r in range(R) if arr[r, k] != 0}
            t[eu] = -1.0; t[ed] = 1.0
            m.add(t, float(mu[k]), float(mu[k]))
    res = m.solve(time_limit=600, gap=1e-9)
    p = np.maximum(np.array([res.x[j] for j in P]), 0.0); p /= p.sum()
    keep = p > 1e-12
    p, LCk, LWk = p[keep], np.array([pool[r][0][0] for r in np.where(keep)[0]]), np.array([pool[r][0][1] for r in np.where(keep)[0]])
    out = []
    for mode in modes:                     # mean deviations of scheduled patients are priced (mean_penalty), not repaired
        w, lc, lw = complete(inst, sched, p, LCk, LWk, mode)
        out.append(Dist(w, lc, lw, scale=1.0, tag=mode))
    return out, float(-res.obj)


# --------------------------------------------------------------------------- master + Benders loop
class _KM:                                                 # the attributes _down_kelley reads from a DROMaster
    def __init__(self, inst: Instance, sc_l):
        c = inst.costs
        self.inst, self.sc_l = inst, sc_l
        self.phi_lo, self.phi_hi = -c.c_ward, c.c_icu + c.c_ward
        self.zeta_lo, self.zeta_hi = 0.0, c.c_ward


def plan_from_y(inst: Instance, y: np.ndarray, starts) -> Solution:
    block = -np.ones(inst.I, int); pos = -np.ones(inst.I, int); st = {}
    bmap = {(blk.types[0], blk.day): b for b, blk in enumerate(inst.blocks)}
    cnt: Dict[int, int] = {}
    for i in range(inst.I):
        for d in range(y.shape[1]):
            if y[i, d] > 0.5:
                b = bmap[(inst.surgeries[i].type, d)]
                block[i] = b; pos[i] = cnt.get(b, 0); cnt[b] = pos[i] + 1
    for b, blk in enumerate(inst.blocks):
        n = cnt.get(b, 0)
        for k in range(blk.K):
            st[(b, k)] = float(starts[b][n][k]) if k < n else 0.0
    return Solution(block, pos, st)


def y_of(inst: Instance, sol: Solution, nd: int) -> np.ndarray:
    y = np.zeros((inst.I, nd))
    for i in range(inst.I):
        if sol.block[i] >= 0:
            y[i, inst.blocks[int(sol.block[i])].day] = 1.0
    return y


def solve_exact_dro_m(inst: Instance, params: Params = Params(), time_limit: float = 3600.0, gap: float = 1e-4,
                      checkpoint: Optional[str] = None, log=print, kelley_time: float = 900.0,
                      seed_plans: Optional[List[Solution]] = None, max_iter: int = 10_000,
                      init_pool: Optional[List[Tuple[np.ndarray, np.ndarray]]] = None, master_gap: float = 1e-7,
                      embed_k: int = 0, embed_within: float = 0.03) -> dict:
    """Benders on the exchangeable reformulation: LB = master bound (exact BC tables + downstream cuts), UB = exact value
    of each master plan (table BC + stabilised-Kelley downstream upper bound).  Checkpointed every iteration."""
    import os, pickle
    t0 = time.time()
    check_exchangeable(inst)
    nd = int(max(b.day for b in inst.blocks)) + 1
    W, starts = bc_tables(inst, params, with_starts=True)
    st = dict(cuts=[], dists=[], emb=[], pool=[], lb=-np.inf, ub=np.inf, best=None, hist=[], elapsed=0.0, seen={})
    if checkpoint and os.path.exists(checkpoint):
        st = pickle.load(open(checkpoint, "rb"))
        log(f"[X] resumed: LB {st['lb']:.2f} UB {st['ub']:.2f} cuts {len(st['cuts'])} dists {len(st['dists'])} "
            f"pool {len(st['pool'])} after {st['elapsed']:.0f}s")
    el0 = st["elapsed"]
    st.setdefault("emb", [])
    if init_pool and not st["pool"]:                       # LOS scenarios found by earlier runs: valid for any plan
        seen_k = set()
        for lc, lw in init_pool:
            k2 = (np.asarray(lc, int).tobytes(), np.asarray(lw, int).tobytes())
            if k2 not in seen_k:
                seen_k.add(k2); st["pool"].append(((np.asarray(lc, int), np.asarray(lw, int)), 0.0))
        log(f"[X] initial LOS pool: {len(st['pool'])} scenarios")

    def save():
        if checkpoint:
            st["elapsed"] = el0 + time.time() - t0
            pickle.dump(st, open(checkpoint + ".tmp", "wb")); os.replace(checkpoint + ".tmp", checkpoint)

    # ---- master
    m = Model()
    bmap = {(blk.types[0], blk.day): b for b, blk in enumerate(inst.blocks)}
    Y: Dict[Tuple[int, int], int] = {}
    xp = []
    for i, s in enumerate(inst.surgeries):
        for d in range(nd):
            if (s.type, d) in bmap:
                Y[(i, d)] = m.binary(inst.first_stage_cost(i, False))
        xp.append(m.binary(inst.first_stage_cost(i, True)))
        t = {Y[(i, d)]: 1.0 for d in range(nd) if (i, d) in Y}; t[xp[i]] = 1.0
        m.add(t, 1.0, 1.0)
    for b, blk in enumerate(inst.blocks):
        tt, d = blk.types[0], blk.day
        z = [m.binary(float(W[b][n])) for n in range(len(W[b]))]
        m.add({j: 1.0 for j in z}, 1.0, 1.0)
        t = {Y[(i, d)]: 1.0 for i, s in enumerate(inst.surgeries) if s.type == tt}
        for n, j in enumerate(z):
            t[j] = t.get(j, 0.0) - n
        m.add(t, 0.0, 0.0)
    by_t: Dict[int, List[int]] = {}
    for i, s in enumerate(inst.surgeries):
        by_t.setdefault(s.type, []).append(i)
    for tt, ids in by_t.items():                           # canonical order: scheduled first, then by day
        for a, b2 in zip(ids[:-1], ids[1:]):
            m.add({xp[a]: 1.0, xp[b2]: -1.0}, hi=0.0)
            t = {Y[(a, d)]: float(d) for d in range(nd) if (a, d) in Y}
            for d in range(nd):
                if (b2, d) in Y:
                    t[Y[(b2, d)]] = t.get(Y[(b2, d)], 0.0) - float(d)
            t[xp[b2]] = -float(nd)
            m.add(t, hi=0.0)
    theta = m.var(0.0, INF, 1.0)

    def add_cut(h, g, y0):
        t = {theta: 1.0}
        for (i, d), j in Y.items():
            if abs(g[i, d]) > 1e-12:
                t[j] = -float(g[i, d])
        m.add(t, lo=float(h - (g * y0).sum()))
    for h, g, y0 in st["cuts"]:
        add_cut(h, g, y0)

    def add_embedded(D: Dist):
        """theta >= E_D[Q(y, l)] + sum_i sigma_i(y) pen_i(D), represented exactly (one excess variable per scenario, day, unit):
        a valid lower bound on the bounded worst case for every y, convex and exact in y -- stronger than its linearisations."""
        c = inst.costs
        pen = mean_penalty(inst, D)
        row = {theta: 1.0}
        for (i, d), j in Y.items():
            if abs(pen[i]) > 1e-12:
                row[j] = row.get(j, 0.0) - float(pen[i])
        for sidx in range(len(D.w)):
            for unit, cap, cc in (("c", inst.icu_beds, c.c_icu), ("w", inst.ward_beds, c.c_ward)):
                for t in range(inst.T):
                    occ: Dict[int, float] = {}
                    for (i, d), j in Y.items():
                        lc, lw = int(D.lc[sidx, i]), int(D.lw[sidx, i])
                        inside = (d <= t < d + lc) if unit == "c" else (d + lc <= t < d + lc + lw)
                        if inside:
                            occ[j] = 1.0
                    if not occ or len(occ) <= cap[t]:
                        continue                                        # can never exceed capacity
                    e = m.var(0.0, INF, 0.0)
                    occ[e] = -1.0
                    m.add(occ, hi=float(cap[t]))                        # e >= occ - cap
                    row[e] = -float(D.w[sidx] * cc)
        m.add(row, lo=0.0)

    def top_k(D: Dist, k: int) -> Dist:
        o = np.argsort(-D.w)[:k]
        return Dist(D.w[o] / D.w[o].sum(), D.lc[o], D.lw[o], tag=D.tag + f"-top{k}")
    if embed_k and not st["emb"] and st["dists"]:          # resumed from a run without embedding: the seed plans' distributions
        for D in st["dists"][:2]:
            st["emb"].append(top_k(D, embed_k))
    for D in st["emb"]:
        add_embedded(D)

    def gap_of():
        return (st["ub"] - st["lb"]) / max(abs(st["ub"]), 1e-9) if np.isfinite(st["ub"]) else np.inf

    def evaluate_plan(sol: Solution, tag: str):
        """Exact plan value: first stage + table BC (+ check against wc_bc_mean) + Kelley downstream; new cuts."""
        from .dro import _down_kelley
        from .evaluate import first_stage_cost
        from .moment import wc_bc_mean
        y0 = y_of(inst, sol, nd)
        key = tuple(np.where(y0.ravel() > 0.5)[0])
        if key in st["seen"]:
            return st["seen"][key], 0
        cnt = np.bincount(sol.block[sol.block >= 0], minlength=inst.B)
        bc_tab = float(sum(W[b][cnt[b]] for b in range(inst.B)))
        bc_ex = float(wc_bc_mean(inst, sol, c_w=inst.costs.w))
        pool_out: list = []
        tk = time.time()
        dn_ub, _ = _down_kelley(_KM(inst, [sc for sc, _ in st["pool"]]), sol, time.time() + kelley_time, pool_out=pool_out)
        known = {(sc[0].tobytes(), sc[1].tobytes()) for sc, _ in st["pool"]}
        for sc, q in pool_out:
            k2 = (sc[0].tobytes(), sc[1].tobytes())
            if k2 not in known:
                known.add(k2); st["pool"].append((sc, q))
        sched = sol.block >= 0
        dists, lpv = dist_from_pool(inst, sched, pool_out)
        n_new = 0
        for D in dists:
            st["dists"].append(D)
            for tie in ("lo", "hi"):
                h, g = cut_at(inst, D, y0, tie)
                st["cuts"].append((h, g, y0)); add_cut(h, g, y0); n_new += 1
        val = first_stage_cost(inst, sol) + bc_ex + dn_ub
        st["seen"][key] = val
        if embed_k and dists and val <= min(st["ub"], val) * (1 + embed_within):
            for D in dists:
                Dk = top_k(D, embed_k); st["emb"].append(Dk); add_embedded(Dk)
            log(f"[X]   embedded {len(dists)} distributions (top {embed_k} scenarios each), total {len(st['emb'])}")
        log(f"[X]   {tag}: {int(sched.sum())} surg  value {val:.2f}  (BC table {bc_tab:.2f} exact {bc_ex:.2f}; down Kelley UB "
            f"{dn_ub:.2f} primal {lpv:.2f}, {time.time() - tk:.0f}s)  +{n_new} cuts")
        if val < st["ub"]:
            st["ub"], st["best"] = val, sol
        return val, n_new

    if seed_plans:
        for k, sp in enumerate(seed_plans):
            # move the seed plan onto the canonical labelling and table start times (value can only improve)
            y0 = y_of(inst, sp, nd)
            cy = np.zeros_like(y0)
            for tt, ids in by_t.items():
                days = sorted(int(np.argmax(y0[i])) for i in ids if y0[i].sum() > 0.5)
                for j, d in zip(ids, days):
                    cy[j, d] = 1.0
            evaluate_plan(plan_from_y(inst, cy, starts), f"seed {k}")
        save()
    it = len(st["hist"])
    while it < max_iter and time.time() - t0 < time_limit:
        it += 1
        tm = time.time()
        res = m.solve(time_limit=max(60.0, time_limit - (time.time() - t0)), gap=master_gap, threads=params.threads)
        if not res.ok:
            log(f"[X] master failed: {res.status}"); break
        st["lb"] = max(st["lb"], float(res.bound))
        y = np.zeros((inst.I, nd))
        for (i, d), j in Y.items():
            y[i, d] = 1.0 if res.x[j] > 0.5 else 0.0
        th = float(res.x[theta])
        # cheap: linearise every stored distribution at the master point first
        n_cheap = 0
        for D in st["dists"]:
            for tie in ("lo", "hi"):
                h, g = cut_at(inst, D, y, tie)
                if h > th + 1e-6 * max(1.0, h):
                    st["cuts"].append((h, g, y.copy())); add_cut(h, g, y); n_cheap += 1
        sol = plan_from_y(inst, y, starts)
        val, n_new = evaluate_plan(sol, f"it {it}")
        st["hist"].append(dict(iter=it, lb=st["lb"], ub=st["ub"], master_obj=float(res.obj), theta=th, value=val,
                               t_master=time.time() - tm, cuts=len(st["cuts"]), pool=len(st["pool"]),
                               t_total=el0 + time.time() - t0, scheduled=int(y.sum())))
        log(f"[X] it {it:3d}  LB {st['lb']:.2f}  UB {st['ub']:.2f}  gap {100 * gap_of():.3f}%  master {res.obj:.2f} "
            f"(theta {th:.0f})  +{n_cheap} cheap cuts  cuts {len(st['cuts'])} pool {len(st['pool'])}  {time.time() - tm:.0f}s")
        save()
        if gap_of() <= gap or (n_new == 0 and n_cheap == 0):
            break
    save()
    return dict(lb=st["lb"], ub=st["ub"], gap=gap_of(), best=st["best"], hist=st["hist"], W=W,
                elapsed=el0 + time.time() - t0)
