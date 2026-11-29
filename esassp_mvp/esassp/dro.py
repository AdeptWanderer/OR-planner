"""Distributionally robust ESASSP: column-and-constraint generation (Algorithm 1) for DRO-M (mean-support ambiguity,
eq. (17)-(18)) and DRO-W (1-Wasserstein ambiguity, eq. (20)-(22)).

Master (relaxation, scenario subset O):
  min  c.x + mu^d.psi + mu^c.phi_ + mu^w.varpi + dBC + ddown
  s.t. (x,s) in X,  McCormick links psi = rho x, phi_ = phi sigma, varpi = zeta sigma  (18c)-(18e)
       for every scenario r:  recourse copy (4b)-(4e)/(5b)-(5e) and the cuts
         dBC_b   >= Q_b(x,s,d^r)   - sum_i d^r_i psi_ib          (24, multi-cut)
         ddown   >= Q^down(x,l^r)  - sum_i (l^c_i phi_i + l^w_i varpi_i)
Separation: exact worst case for the current (x, s, rho, phi, zeta) — see ``subproblems``.
Termination: (UB - LB)/UB <= gap, with LB = dual bound of the master and UB from the true sub-problem values.

DRO-W (derived here: Appendix D with the algorithm is not part of the paper PDF) uses one multiplier nu for the
duration ball and one multiplier phi_W for the LOS ball, and for every empirical sample n and scenario r the cut
         dBC_{n,b} >= Q_b(d^r) - nu * sum_{i in b} |d^r_i - d^n_i|,
         ddown_n   >= Q^down(l^r) - phi_W * sum_{i sched} (|l^c,r_i - l^c,n_i| + |l^w,r_i - l^w,n_i|).
Recourse copies are shared by all n, so the master grows with the number of scenarios, not with N * scenarios.
"""
from __future__ import annotations

import time
from typing import Dict, List, Optional, Tuple

import numpy as np

from .evaluate import Scenarios, down_cost, nominal_scenario, sample_scenarios, first_stage_cost
from .formulations import FirstStage, add_bc_recourse, add_down_recourse
from .milp import INF, Model
from .model import Instance, Solution, mean_allocation
from .result import Params, Result
from .subproblems import bc_sub, down_sub

Expr = Tuple[float, Dict[int, float]]


def _mccormick(m: Model, P: int, base: int, lo: float, hi: float, A: Expr):
    """P = base * A  with A in [0,1] a linear expression and base in [lo, hi]."""
    c0, terms = A
    def row(coefs, const_lo=None, **kw):
        m.add(coefs, **kw)
    t = {P: 1.0}
    for j, v in terms.items(): t[j] = t.get(j, 0.0) - lo * v
    m.add(t, lo=lo * c0)                                       # P >= lo A
    t = {P: 1.0}
    for j, v in terms.items(): t[j] = t.get(j, 0.0) - hi * v
    m.add(t, hi=hi * c0)                                       # P <= hi A
    t = {P: 1.0, base: -1.0}
    for j, v in terms.items(): t[j] = t.get(j, 0.0) - hi * v
    m.add(t, lo=-hi + hi * c0)                                 # P >= base - hi (1 - A)
    t = {P: 1.0, base: -1.0}
    for j, v in terms.items(): t[j] = t.get(j, 0.0) - lo * v
    m.add(t, hi=-lo + lo * c0)                                 # P <= base - lo (1 - A)


class DROMaster:
    def __init__(self, inst: Instance, params: Params, kind: str, downstream: bool = True, scheduling: bool = True,
                 fixed: Optional[Solution] = None, empirical: Optional[Scenarios] = None):
        assert kind in ("M", "W")
        self.inst, self.p, self.kind = inst, params, kind
        self.downstream, self.scheduling = downstream, scheduling
        c = inst.costs
        self.cw = c.w if scheduling else 0.0
        Kmax = max(b.K for b in inst.blocks)
        self.rho_lo = -c.g
        self.rho_hi = 2 * c.o + c.g + self.cw * Kmax
        self.phi_lo, self.phi_hi = -c.c_ward, c.c_icu + c.c_ward
        self.zeta_lo, self.zeta_hi = 0.0, c.c_ward
        m = self.m = Model()
        self.fs = fs = FirstStage(m, inst, symmetry=params.symmetry and fixed is None)
        if fixed is not None:
            for i in range(inst.I):
                bb = int(fixed.block[i])
                for (ii, b, k), j in fs.x.items():
                    if ii == i:
                        m.fix(j, 1.0 if (b == bb and k == int(fixed.pos[i])) else 0.0)
                m.fix(fs.xp[i], 1.0 if bb < 0 else 0.0)
            for (b, k), j in fs.s.items():
                m.fix(j, fixed.start.get((b, k), 0.0))
        self.sc_d: List[np.ndarray] = []; self.sc_l: List[Tuple[np.ndarray, np.ndarray]] = []
        self.bc_copies: list = []; self.down_copies: list = []
        self.bc_cuts: List[set] = []; self.down_cuts: List[set] = []      # DRO-W: samples n with a cut for scenario r
        sig = {i: (1.0, {j: -1.0 for j in [fs.xp[i]]}) for i in range(inst.I)}     # sigma_i = 1 - xp_i
        self.sigma = sig
        big_d = float(inst.hi_d.sum()) * max(abs(self.rho_lo), self.rho_hi) + 1.0
        big_l = float((inst.hi_c + inst.hi_w).sum()) * max(abs(self.phi_lo), self.phi_hi) + 1.0
        if kind == "M":
            self.rho = [m.var(self.rho_lo, self.rho_hi) for _ in range(inst.I)]
            self.psi: Dict[Tuple[int, int], int] = {}
            for i in range(inst.I):
                for b in fs.elig[i]:
                    P = m.var(min(self.rho_lo, 0.0), max(self.rho_hi, 0.0), inst.surgeries[i].mu_d)
                    self.psi[(i, b)] = P
                    _mccormick(m, P, self.rho[i], self.rho_lo, self.rho_hi, (0.0, fs.a(i, b)))
                if params.rho_bound:                                               # valid inequality (26)
                    t = {self.rho[i]: 1.0}
                    for b in fs.elig[i]:
                        for k in range(inst.blocks[b].K):
                            t[fs.x[(i, b, k)]] = -(c.g + 2 * c.o + (inst.blocks[b].K - k) * self.cw)
                    m.add(t, hi=0.0)
            if downstream:
                self.phi = [m.var(self.phi_lo, self.phi_hi) for _ in range(inst.I)]
                self.zeta = [m.var(self.zeta_lo, self.zeta_hi) for _ in range(inst.I)]
                self.phis, self.zetas = [], []
                for i in range(inst.I):
                    P1 = m.var(min(self.phi_lo, 0.0), max(self.phi_hi, 0.0), inst.surgeries[i].mu_c)
                    P2 = m.var(0.0, self.zeta_hi, inst.surgeries[i].mu_w)
                    _mccormick(m, P1, self.phi[i], self.phi_lo, self.phi_hi, sig[i])
                    _mccormick(m, P2, self.zeta[i], self.zeta_lo, self.zeta_hi, sig[i])
                    self.phis.append(P1); self.zetas.append(P2)
            self.dbc = [m.var(-big_d, INF, 1.0) for _ in range(inst.B)] if params.multicut else [m.var(-big_d * inst.B, INF, 1.0)]
            self.ddown = m.var(-big_l, INF, 1.0) if downstream else None
        else:
            assert empirical is not None
            self.emp = empirical
            N = empirical.n
            self.nu_hi = self.rho_hi
            self.phiw_hi = c.c_icu + c.c_ward
            self.nu = m.var(0.0, self.nu_hi, params.eps_d)
            self.kappa: Dict[Tuple[int, int], int] = {}
            for i in range(inst.I):
                for b in fs.elig[i]:
                    P = m.var(0.0, self.nu_hi)
                    self.kappa[(i, b)] = P
                    _mccormick(m, P, self.nu, 0.0, self.nu_hi, (0.0, fs.a(i, b)))
            if downstream:
                self.phiw = m.var(0.0, self.phiw_hi, params.eps_l)
                self.pi = []
                for i in range(inst.I):
                    P = m.var(0.0, self.phiw_hi)
                    _mccormick(m, P, self.phiw, 0.0, self.phiw_hi, sig[i])
                    self.pi.append(P)
            lbd = -float(inst.hi_d.sum()) * self.nu_hi - 1.0
            self.dbc_n = [[m.var(lbd, INF, 1.0 / N) for _ in range(inst.B)] for _ in range(N)]
            self.ddown_n = [m.var(-float((inst.hi_c + inst.hi_w).sum()) * self.phiw_hi - 1.0, INF, 1.0 / N) for _ in range(N)] \
                if downstream else None

    # ------------------------------------------------------------------ scenarios
    def find_d(self, d: np.ndarray) -> int:
        for r, e in enumerate(self.sc_d):
            if np.allclose(d, e):
                return r
        return -1

    def find_l(self, lc: np.ndarray, lw: np.ndarray) -> int:
        for r, (a, b) in enumerate(self.sc_l):
            if np.array_equal(lc, a) and np.array_equal(lw, b):
                return r
        return -1

    def add_bc_scenario(self, d: np.ndarray, ns: Optional[List[int]] = None) -> bool:
        """Add duration scenario d.  DRO-W: cuts only for the empirical samples ``ns`` (None = all samples);
        an existing scenario only receives the missing (r, n) cuts.  Returns True if anything was added."""
        inst, m, fs = self.inst, self.m, self.fs
        r = self.find_d(d)
        if r < 0:
            self.sc_d.append(d.copy())
            self.bc_copies.append(add_bc_recourse(fs, d, 0.0, c_w=self.cw))
            self.bc_cuts.append(set())
            r = len(self.sc_d) - 1
        elif self.kind == "M":
            return False
        cp, d = self.bc_copies[r], self.sc_d[r]
        if self.kind == "M":
            cuts = []
            for b in range(inst.B):
                t = dict(cp.cost_terms[b])
                for i in range(inst.I):
                    if (i, b) in self.psi:
                        t[self.psi[(i, b)]] = t.get(self.psi[(i, b)], 0.0) - float(d[i])
                cuts.append(t)
            if self.p.multicut:
                for b in range(inst.B):
                    t = cuts[b]; t[self.dbc[b]] = t.get(self.dbc[b], 0.0) - 1.0
                    m.add(t, hi=0.0)
            else:
                t: Dict[int, float] = {}
                for cb in cuts:
                    for j, v in cb.items(): t[j] = t.get(j, 0.0) + v
                t[self.dbc[0]] = -1.0
                m.add(t, hi=0.0)
            return True
        added = False
        for n in (range(self.emp.n) if ns is None else ns):
            if n in self.bc_cuts[r]:
                continue
            self.bc_cuts[r].add(n); added = True
            for b in range(inst.B):
                t = dict(cp.cost_terms[b])
                for i in range(inst.I):
                    if (i, b) in self.kappa:
                        dev = abs(float(d[i]) - float(self.emp.d[n, i]))
                        if dev > 0:
                            t[self.kappa[(i, b)]] = t.get(self.kappa[(i, b)], 0.0) - dev
                t[self.dbc_n[n][b]] = t.get(self.dbc_n[n][b], 0.0) - 1.0
                m.add(t, hi=0.0)
        return added

    def add_down_scenario(self, lc: np.ndarray, lw: np.ndarray, ns: Optional[List[int]] = None) -> bool:
        inst, m, fs = self.inst, self.m, self.fs
        r = self.find_l(lc, lw)
        if r < 0:
            self.sc_l.append((lc.copy(), lw.copy()))
            self.down_copies.append(add_down_recourse(fs, lc, lw, 0.0))
            self.down_cuts.append(set())
            r = len(self.sc_l) - 1
        elif self.kind == "M":
            return False
        cp, (lc, lw) = self.down_copies[r], self.sc_l[r]
        if self.kind == "M":
            t = dict(cp.cost_terms)
            for i in range(inst.I):
                t[self.phis[i]] = t.get(self.phis[i], 0.0) - float(lc[i])
                t[self.zetas[i]] = t.get(self.zetas[i], 0.0) - float(lw[i])
            t[self.ddown] = -1.0
            m.add(t, hi=0.0)
            return True
        added = False
        for n in (range(self.emp.n) if ns is None else ns):
            if n in self.down_cuts[r]:
                continue
            self.down_cuts[r].add(n); added = True
            t = dict(cp.cost_terms)
            for i in range(inst.I):
                dev = abs(int(lc[i]) - int(self.emp.lc[n, i])) + abs(int(lw[i]) - int(self.emp.lw[n, i]))
                if dev:
                    t[self.pi[i]] = t.get(self.pi[i], 0.0) - dev
            t[self.ddown_n[n]] = t.get(self.ddown_n[n], 0.0) - 1.0
            m.add(t, hi=0.0)
        return added

    def plan_bounds(self, sol: Solution) -> Dict[int, Tuple[float, float]]:
        """Column-bound overrides that fix (x, xp, s) to the plan ``sol`` (everything else stays free)."""
        fs, inst = self.fs, self.inst
        bd: Dict[int, Tuple[float, float]] = {}
        for (i, b, k), j in fs.x.items():
            v = 1.0 if (int(sol.block[i]) == b and int(sol.pos[i]) == k) else 0.0
            bd[j] = (v, v)
        for i in range(inst.I):
            v = 1.0 if sol.block[i] < 0 else 0.0
            bd[fs.xp[i]] = (v, v)
        for (b, k), j in fs.s.items():
            v = float(sol.start.get((b, k), 0.0)); bd[j] = (v, v)
        return bd

    # ------------------------------------------------------------------ master solve
    def solve(self, time_limit: float, gap: Optional[float] = None, start=None, bounds=None):
        if gap is None:
            gap = self.p.master_gap if self.p.master_gap is not None else min(self.p.gap / 4, 1e-3)
        # MIP start only as a complete, verified-feasible vector (a partial hint was accepted by HiGHS as an invalid incumbent)
        if self.p.backend == "neos" and not bounds:
            from .neos import solve_model                  # CPLEX on the NEOS Server (the paper's solver)
            res = solve_model(self.m, time_limit, gap, threads=self.p.neos_threads, log=self.p.log)
        else:
            res = self.m.solve(time_limit=time_limit, gap=gap, threads=self.p.threads, start=start, bounds=bounds)
        if not res.ok:
            raise RuntimeError(f"master failed: {res.status}")
        sol = self.fs.extract(res.x)
        return res, sol


def _separate(M: DROMaster, x: np.ndarray, sol: Solution, obj: float):
    """Exact worst case at the master point x.  Returns (true objective of (sol, multipliers in x), violated
    duration scenarios [(violation, d, n)], violated LOS scenarios [(violation, lc, lw, n)]); n = sample (DRO-W)."""
    inst, params, kind = M.inst, M.p, M.kind
    method = params.sub_method
    new_d: list = []; new_l: list = []
    if kind == "M":
        rho = np.array([x[j] for j in M.rho])
        sumV = 0.0; sumdelta = 0.0; viol_bc = 0.0
        dstar = inst.mu_d.copy()
        for b in range(inst.B):
            v, d = bc_sub(inst, sol, b, rho=rho, method=method)
            sumV += v
            if params.multicut:
                dl = x[M.dbc[b]]; sumdelta += dl; viol_bc += max(0.0, v - dl)
            msk = ~np.isnan(d); dstar[msk] = d[msk]
        if not params.multicut:
            sumdelta = x[M.dbc[0]]; viol_bc = max(0.0, sumV - sumdelta)
        V_down = d_down = 0.0
        if M.downstream:
            phi = np.array([x[j] for j in M.phi]); zeta = np.array([x[j] for j in M.zeta])
            V_down, lcs, lws = down_sub(inst, sol, phi=phi, zeta=zeta)
            d_down = x[M.ddown]
            if V_down - d_down > 1e-6 * max(1.0, abs(V_down)):
                new_l.append((V_down - d_down, lcs, lws, None))
        if viol_bc > 1e-6 * max(1.0, abs(sumV)):
            new_d.append((viol_bc, dstar, None))
        return obj - sumdelta - d_down + sumV + V_down, new_d, new_l
    emp = M.emp; N = emp.n
    nu = float(x[M.nu]); phiw = float(x[M.phiw]) if M.downstream else 0.0
    tot_extra = tot_delta = 0.0
    for n in range(N):
        dstar = emp.d[n].copy(); sumV = sumdelta = 0.0
        for b in range(inst.B):
            v, d = bc_sub(inst, sol, b, nu=nu, dn=emp.d[n], method=method)
            sumV += v; sumdelta += x[M.dbc_n[n][b]]
            msk = ~np.isnan(d); dstar[msk] = d[msk]
        tot_extra += sumV / N; tot_delta += sumdelta / N
        if sumV > sumdelta + 1e-6:
            new_d.append((sumV - sumdelta, dstar, n))
        if M.downstream:
            v, lcs, lws = down_sub(inst, sol, phiW=phiw, lcn=emp.lc[n], lwn=emp.lw[n])
            dn_ = x[M.ddown_n[n]]
            tot_extra += v / N; tot_delta += dn_ / N
            if v > dn_ + 1e-6:
                new_l.append((v - dn_, lcs, lws, n))
    return obj - tot_delta + tot_extra, new_d, new_l


def _add(M: DROMaster, new_d: list, new_l: list, cap: int) -> int:
    """Add the most violated scenarios.  DRO-M: one duration + one LOS scenario.  DRO-W: up to ``cap`` *new*
    scenarios per kind, each with cuts for the sample that produced it (``w_cuts='own'``) or for all samples
    ('all', the textbook variant); cuts of known scenarios for further samples are always added."""
    added = 0
    if M.kind == "M":
        for _, d, _n in sorted(new_d, key=lambda z: -z[0])[:1]:
            added += M.add_bc_scenario(d)
        for _, lc, lw, _n in sorted(new_l, key=lambda z: -z[0])[:1]:
            added += M.add_down_scenario(lc, lw)
        return added
    own = M.p.w_cuts == "own"
    fresh = 0
    for _, d, n in sorted(new_d, key=lambda z: -z[0]):
        is_new = M.find_d(d) < 0
        if is_new and fresh >= cap:
            continue
        if M.add_bc_scenario(d, [n] if own else None):
            added += 1; fresh += is_new
    fresh = 0
    for _, lc, lw, n in sorted(new_l, key=lambda z: -z[0]):
        is_new = M.find_l(lc, lw) < 0
        if is_new and fresh >= cap:
            continue
        if M.add_down_scenario(lc, lw, [n] if own else None):
            added += 1; fresh += is_new
    return added


def _sig(sol: Solution) -> tuple:
    return tuple(int(b) for b in sol.block) + tuple(int(k) for k in sol.pos) + \
        tuple(round(v, 6) for _, v in sorted(sol.start.items()))


def _down_kelley(M: DROMaster, sol: Solution, deadline: float, tol: float = 1e-4, alpha: float = 0.7,
                 pool_out: Optional[list] = None, centre_out: Optional[list] = None):
    """DRO-M, plan fixed: min_{phi, zeta} mu_c.phi + mu_w.zeta + max_l [Q^down(l) - l^c.phi - l^w.zeta] over the
    scheduled patients only, on a tiny LP (~2 |scheduled| columns) instead of the full master LP.  Q^down(l^r) is a
    constant for a fixed plan.  Kelley's cutting planes zig-zag badly here (400 cuts left a 25 % gap at R-70), so the
    separation point is stabilised *in-out* (Ben-Ameur & Neto): y = alpha * centre + (1 - alpha) * x_LP, where the
    centre is the best point so far; if the cut found at y does not cut off x_LP, alpha is reset to 0 (plain Kelley step).
    Stops when (best UB - LP bound) <= tol * |best UB|.  Returns (value upper bound, binding LOS scenarios)."""
    inst = M.inst
    sched = [int(i) for i in np.where(sol.block >= 0)[0]]
    if not sched:
        return float(down_cost(inst, sol, inst.mu_c[None, :].round(), inst.mu_w[None, :].round())[0][0]), []
    mc, mw = inst.mu_c[sched], inst.mu_w[sched]
    scen = list(M.sc_l)
    qs = [float(down_cost(inst, sol, lc[None, :], lw[None, :])[0][0]) for lc, lw in scen]
    ub_best, centre, binding = np.inf, None, []
    big = float((inst.hi_c + inst.hi_w).sum()) * max(abs(M.phi_lo), M.phi_hi) + 1.0
    m = Model()
    ph = [m.var(M.phi_lo, M.phi_hi, float(inst.mu_c[i])) for i in sched]
    ze = [m.var(M.zeta_lo, M.zeta_hi, float(inst.mu_w[i])) for i in sched]
    t = m.var(-big, INF, 1.0)

    def cut(lc, lw, q):
        terms = {t: 1.0}
        for k, i in enumerate(sched):
            terms[ph[k]] = float(lc[i]); terms[ze[k]] = float(lw[i])
        m.add(terms, lo=q)
    for (lc, lw), q in zip(scen, qs):
        cut(lc, lw, q)

    def value_at(pz):                                   # exact max_l at a multiplier point: (UB, scenario, V)
        phi = np.zeros(inst.I); zeta = np.zeros(inst.I)
        phi[sched] = pz[:len(sched)]; zeta[sched] = pz[len(sched):]
        V, lcs, lws = down_sub(inst, sol, phi=phi, zeta=zeta)
        return float(mc @ phi[sched] + mw @ zeta[sched]) + V, lcs, lws

    a = alpha
    while time.time() < deadline:
        r = m.solve(time_limit=max(deadline - time.time(), 1.0), gap=1e-9)
        if not r.ok:
            break
        xlp = np.array([r.x[j] for j in ph + ze]); lb = r.obj
        if np.isfinite(ub_best) and ub_best - lb <= tol * max(1.0, abs(ub_best)):
            break
        y = xlp if centre is None else a * centre + (1 - a) * xlp
        ub, lcs, lws = value_at(y)
        if ub < ub_best:
            ub_best, centre = ub, y.copy()
        q = float(down_cost(inst, sol, lcs[None, :], lws[None, :])[0][0])
        # does the new cut cut off the LP point?  (t_LP < q - l.x_LP)
        lhs = r.x[t] + float(np.concatenate([lcs[sched], lws[sched]]) @ xlp)
        if lhs < q - 1e-6 * max(1.0, abs(q)):
            cut(lcs, lws, q); scen.append((lcs, lws)); qs.append(q)
            a = alpha
        elif a > 0:
            a = 0.0                                     # mis-price: next step separates at x_LP itself
            continue
        else:                                           # Kelley step adds nothing: LP is exact
            ub_best = min(ub_best, lb); break
    if centre is not None:
        act = [q - float(np.concatenate([lc[sched], lw[sched]]) @ centre) for (lc, lw), q in zip(scen, qs)]
        top = max(act)
        binding = [sc for sc, v in zip(scen, act) if v >= top - 1e-6 * max(1.0, abs(top))]
        # keep the scenarios that support the centre (the cuts active there) -- they are what the master needs
        tight = sorted(range(len(scen)), key=lambda k: -act[k])[:max(len(binding), 2 * len(sched))]
        binding = [scen[k] for k in tight]
    if centre_out is not None and centre is not None:   # best multipliers (phi, zeta) per patient, full length I
        phi = np.zeros(inst.I); zeta = np.zeros(inst.I)
        phi[sched] = centre[:len(sched)]; zeta[sched] = centre[len(sched):]
        centre_out.extend([phi, zeta])
    if pool_out is not None:                            # every scenario seen (with Q at this plan): for the exact solver
        pool_out.extend(zip(scen, qs))
    return ub_best, binding


def _polish(M: DROMaster, sol: Solution, deadline: float, cap: int):
    """C&CG with the plan fixed (an LP): the exact worst-case value of ``sol`` (the master's multipliers were chosen
    against a few scenarios only, so its first estimate is loose), the worst-case scenarios it needs (they are valid
    for the master too and are kept) and a complete feasible master vector for a MIP start.
    Returns (upper bound on the plan's DRO objective, full vector or None, #added)."""
    bd = M.plan_bounds(sol)
    ub_best, xfull, n_added = np.inf, None, 0
    if M.kind == "M" and M.downstream:                 # LOS part first, on its own tiny LP; keep the binding scenarios
        _, binding = _down_kelley(M, sol, time.time() + 0.6 * max(deadline - time.time(), 0.0))
        for lc, lw in binding:
            n_added += M.add_down_scenario(lc, lw)
    while time.time() < deadline:
        r = M.m.solve(time_limit=max(deadline - time.time(), 1.0), gap=1e-9, threads=M.p.threads, bounds=bd)
        if not r.ok:
            break
        ub, nd, nl = _separate(M, r.x, sol, r.obj)
        ub_best = min(ub_best, ub)
        if ub - r.obj <= 1e-6 * max(1.0, abs(ub)):
            xfull = r.x; break
        a = _add(M, nd, nl, cap)
        n_added += a
        if a == 0:
            xfull = r.x; break
    return ub_best, xfull, n_added


def _min_convex_1d(f, lo: float, hi: float, deadline: float, tol: float = 1e-6, max_eval: int = 60):
    """Minimise a convex piecewise-linear f on [lo, hi]; f(v) -> (value, subgradient).  1-D cutting planes with the
    exact minimiser of the max of the lines (a handful of evaluations for a scalar multiplier).
    Returns (best value = a valid upper bound on min f, argmin, lower bound)."""
    pts = []
    best_v, best_x = np.inf, lo

    def model(x):
        return max(v + g * (x - xi) for xi, v, g in pts)
    for x in (lo, hi):
        v, g = f(x); pts.append((x, v, g))
        if v < best_v: best_v, best_x = v, x
    lb = -np.inf
    while len(pts) < max_eval and time.time() < deadline:
        cand = {lo, hi}
        for i in range(len(pts)):
            for j in range(i + 1, len(pts)):
                (xi, vi, gi), (xj, vj, gj) = pts[i], pts[j]
                if abs(gi - gj) > 1e-12:
                    x = (vj - vi + gi * xi - gj * xj) / (gi - gj)
                    if lo <= x <= hi:
                        cand.add(x)
        x = min(cand, key=model); lb = model(x)
        if best_v - lb <= tol * max(1.0, abs(best_v)):
            break
        v, g = f(x); pts.append((x, v, g))
        if v < best_v: best_v, best_x = v, x
    return best_v, best_x, lb


def plan_value(M: DROMaster, sol: Solution, deadline: float) -> float:
    """Exact DRO objective of a fixed plan, computed outside the master and without adding anything to it
    (a valid upper bound for C&CG).  DRO-M: per-block moment LPs over the 2^m box vertices (durations) + in-out
    stabilised Kelley on the LOS multipliers.  DRO-W: the two scalar multipliers (nu, phi_W) by 1-D cutting planes."""
    inst, p = M.inst, M.p
    val = first_stage_cost(inst, sol)
    if M.kind == "M":
        from .moment import wc_bc_mean
        val += wc_bc_mean(inst, sol, c_w=M.cw)
        if M.downstream:
            v, _ = _down_kelley(M, sol, deadline)
            val += v
        return float(val)
    emp, N = M.emp, M.emp.n

    def f_bc(nu):
        tot = dist = 0.0
        for n in range(N):
            for b in range(inst.B):
                v, d = bc_sub(inst, sol, b, nu=nu, dn=emp.d[n], method=p.sub_method)
                tot += v
                msk = ~np.isnan(d)
                dist += float(np.abs(d[msk] - emp.d[n][msk]).sum())
        return p.eps_d * nu + tot / N, p.eps_d - dist / N
    v_bc, _, _ = _min_convex_1d(f_bc, 0.0, M.nu_hi, deadline)
    val += v_bc
    if M.downstream:
        sch = sol.block >= 0

        def f_dn(phi):
            tot = dist = 0.0
            for n in range(N):
                v, lcs, lws = down_sub(inst, sol, phiW=phi, lcn=emp.lc[n], lwn=emp.lw[n])
                tot += v
                dist += float(np.abs(lcs[sch] - emp.lc[n][sch]).sum() + np.abs(lws[sch] - emp.lw[n][sch]).sum())
            return p.eps_l * phi + tot / N, p.eps_l - dist / N
        v_dn, _, _ = _min_convex_1d(f_dn, 0.0, M.phiw_hi, deadline)
        val += v_dn
    return float(val)


def _prune(M: DROMaster, x: np.ndarray, sol: Solution, empirical, fixed, keep_max: Optional[int] = None) -> DROMaster:
    """Rebuild the master with only the (scenario, sample) cuts that are (nearly) tight at the master point x.
    Any subset of scenarios gives a relaxation, so LB stays valid; separation re-adds whatever is needed.
    Used to keep the master under NEOS' 16 MB upload limit."""
    from .subproblems import _block_cost_rows
    inst = M.inst
    tol = lambda v: 1e-6 * max(1.0, abs(v)) + 1e-6
    N = 1 if M.kind == "M" else M.emp.n
    keep_bc = {0: set(range(N)) if M.kind == "W" else None}
    score: Dict[int, int] = {}                             # tight cuts per duration scenario
    keep_dn = {0: set(range(N)) if M.kind == "W" else None} if M.sc_l else {}
    D = np.array(M.sc_d)
    if M.kind == "W":
        nu = float(x[M.nu])
        for b in range(inst.B):
            order = sol.order(b)
            if not order:
                continue
            q = _block_cost_rows(inst, sol, b, order, D[:, order], c_w=M.cw)
            for r in range(len(D)):
                for n in M.bc_cuts[r]:
                    v = q[r] - nu * float(np.abs(D[r, order] - M.emp.d[n, order]).sum())
                    if v >= x[M.dbc_n[n][b]] - tol(v):
                        keep_bc.setdefault(r, set()).add(n); score[r] = score.get(r, 0) + 1
        if M.downstream:
            phi = float(x[M.phiw]); sch = sol.block >= 0
            for r, (lc, lw) in enumerate(M.sc_l):
                q = float(down_cost(inst, sol, lc[None, :], lw[None, :])[0][0])
                for n in M.down_cuts[r]:
                    dev = float(np.abs(lc[sch] - M.emp.lc[n][sch]).sum() + np.abs(lw[sch] - M.emp.lw[n][sch]).sum())
                    v = q - phi * dev
                    if v >= x[M.ddown_n[n]] - tol(v):
                        keep_dn.setdefault(r, set()).add(n)
    else:
        rho = np.array([x[j] for j in M.rho])
        for b in range(inst.B):
            order = sol.order(b)
            if not order:
                continue
            q = _block_cost_rows(inst, sol, b, order, D[:, order], c_w=M.cw)
            dl = x[M.dbc[b]] if M.p.multicut else None
            for r in range(len(D)):
                v = q[r] - float(rho[order] @ D[r, order])
                if dl is None or v >= dl - tol(v):
                    keep_bc[r] = None; score[r] = score.get(r, 0) + 1
        if M.downstream:
            phi = np.array([x[j] for j in M.phi]); zeta = np.array([x[j] for j in M.zeta]); sch = sol.block >= 0
            for r, (lc, lw) in enumerate(M.sc_l):
                v = float(down_cost(inst, sol, lc[None, :], lw[None, :])[0][0]) - float(phi[sch] @ lc[sch] + zeta[sch] @ lw[sch])
                if v >= x[M.ddown] - tol(v):
                    keep_dn[r] = None
    if keep_max is not None and len(keep_bc) > keep_max:  # still too big: keep the scenarios with most tight cuts
        ranked = sorted((r for r in keep_bc if r != 0), key=lambda r: -score.get(r, 0))
        keep_bc = {r: keep_bc[r] for r in [0] + ranked[:max(0, keep_max - 1)]}
    M2 = DROMaster(inst, M.p, M.kind, M.downstream, M.scheduling, fixed, empirical)
    for r in sorted(keep_bc):
        M2.add_bc_scenario(M.sc_d[r], sorted(keep_bc[r]) if keep_bc[r] is not None else None)
    for r in sorted(keep_dn):
        M2.add_down_scenario(M.sc_l[r][0], M.sc_l[r][1], sorted(keep_dn[r]) if keep_dn[r] is not None else None)
    return M2


def _save_ck(path: str, M: DROMaster, state: dict):
    import pickle, os
    bc = [(d, sorted(M.bc_cuts[r]) if M.kind == "W" else None) for r, d in enumerate(M.sc_d)]
    dn = [(lc, lw, sorted(M.down_cuts[r]) if M.kind == "W" else None) for r, (lc, lw) in enumerate(M.sc_l)]
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(dict(state, kind=M.kind, I=M.inst.I, B=M.inst.B, bc=bc, down=dn), f)
    os.replace(tmp, path)


def solve_dro(inst: Instance, kind: str = "M", params: Params = Params(), downstream: bool = True,
              scheduling: bool = True, fixed: Optional[Solution] = None, empirical: Optional[Scenarios] = None) -> Result:
    """Run C&CG.  kind = "M" (mean-support) or "W" (Wasserstein).

    Accelerations (all keep LB / UB valid): ``polish`` re-optimises the multipliers of every new incumbent plan with the
    plan fixed (exact UB) and hands the master a complete MIP start; ``w_cuts='own'`` adds DRO-W cuts per sample;
    the master MIP gap shrinks with the C&CG gap; ``checkpoint`` saves the scenario set / bounds / incumbent after every
    iteration and resumes from it (``time_limit`` is then the budget of this call, ``Result.time`` is cumulative)."""
    import os, pickle
    t0 = time.time()
    log = params.log or (lambda s: None)
    if kind == "W" and empirical is None:
        empirical = sample_scenarios(inst, params.n_scenarios, np.random.default_rng(params.seed))
    M = DROMaster(inst, params, kind, downstream, scheduling, fixed, empirical)
    LB, UB = -np.inf, np.inf
    best: Optional[Solution] = None
    hist: List[Dict[str, float]] = []
    elapsed0 = 0.0
    values: Dict[tuple, float] = {}               # polished plan -> UB
    ck = params.checkpoint
    if ck and os.path.exists(ck):
        with open(ck, "rb") as f:
            st = pickle.load(f)
        if (st["kind"], st["I"], st["B"]) != (kind, inst.I, inst.B):
            raise ValueError(f"checkpoint {ck} belongs to another run")
        for d, ns in st["bc"]:
            M.add_bc_scenario(np.asarray(d), ns)
        for lc, lw, ns in st["down"]:
            M.add_down_scenario(np.asarray(lc), np.asarray(lw), ns)
        LB, UB, hist, elapsed0 = st["LB"], st["UB"], st["hist"], st["elapsed"]
        best = st["best"]; values = st.get("values", {})
        log(f"[{kind}] resumed from {ck}: LB {LB:.2f} UB {UB:.2f} |O|={len(M.sc_d)}/{len(M.sc_l)} after {elapsed0:.0f}s")
    else:
        nom = nominal_scenario(inst)
        M.add_bc_scenario(nom.d[0])
        if downstream:
            M.add_down_scenario(nom.lc[0], nom.lw[0])
    status = "max_iter"
    cap = 1 if kind == "M" else (params.max_new_scenarios or max(2, (empirical.n // 3)))
    t_sub_total = t_master_total = t_pol_total = 0.0
    warm = None
    do_polish = params.polish and fixed is None

    def gap_of():
        return (UB - LB) / max(abs(UB), 1e-9) if np.isfinite(UB) and np.isfinite(LB) else np.inf

    if do_polish and params.polish_mode == "lp" and params.warm_start and best is not None:   # resumed: MIP start
        ub, warm, _ = _polish(M, best, time.time() + params.polish_time, cap)
        UB = min(UB, ub)
    if do_polish:                                  # seed plans (e.g. other models' solutions): exact values are valid UBs
        for sp in (params.seed_plans or []):
            sg = _sig(sp)
            if sg not in values:
                values[sg] = plan_value(M, sp, time.time() + params.polish_time) if params.polish_mode == "exact" \
                    else _polish(M, sp, time.time() + params.polish_time, cap)[0]
                log(f"[{kind}] seed plan ({int((sp.block >= 0).sum())} surgeries): value {values[sg]:.2f}")
                if values[sg] < UB:
                    UB, best = values[sg], sp.copy()
    if params.init_lb is not None:
        LB = max(LB, params.init_lb)
    it = len(hist)
    last = None
    while it < params.max_iter:
        it += 1
        remaining = params.time_limit - (time.time() - t0)
        if remaining <= 0.5:
            status = "time_limit"; break
        mg = params.master_gap if params.master_gap is not None else min(params.gap / 4, 1e-3)
        if params.master_gap is not None and np.isfinite(gap_of()):
            mg = min(mg, max(gap_of() / 4, params.gap / 2))
        if params.max_master_mb and last is None and params.prune_drop and len(M.sc_d) > 2:
            # resumed from a checkpoint: no master point yet to judge which cuts bind -> keep the nominal and the most
            # recent scenarios until the master fits (any subset is a relaxation, LB stays valid)
            import tempfile, os as _os
            keep = len(M.sc_d)
            while True:
                with tempfile.NamedTemporaryFile(suffix=".mps", delete=False) as tf:
                    fn = tf.name
                M.m.write_mps_compact(fn); mb = _os.path.getsize(fn) / 1e6; _os.remove(fn)
                if mb <= params.max_master_mb or keep <= 2:
                    break
                keep = max(2, int(keep * params.max_master_mb / mb * 0.9))
                idx = [0] + list(range(max(1, len(M.sc_d) - keep + 1), len(M.sc_d)))
                old_M = M
                M = DROMaster(inst, params, kind, downstream, scheduling, fixed, empirical)
                for r in idx:
                    M.add_bc_scenario(old_M.sc_d[r], sorted(old_M.bc_cuts[r]) if kind == "W" else None)
                lidx = [0] + list(range(max(1, len(old_M.sc_l) - keep + 1), len(old_M.sc_l)))
                for r in lidx:
                    if r < len(old_M.sc_l):
                        M.add_down_scenario(old_M.sc_l[r][0], old_M.sc_l[r][1], sorted(old_M.down_cuts[r]) if kind == "W" else None)
                log(f"[{kind}] resumed master {mb:.1f} MB > {params.max_master_mb} MB: kept {len(M.sc_d)}/{len(M.sc_l)} recent scenarios")
        if params.max_master_mb and last is not None:          # keep the master uploadable (NEOS: 16 MB)
            import tempfile, os as _os
            with tempfile.NamedTemporaryFile(suffix=".mps", delete=False) as tf:
                fn = tf.name
            M.m.write_mps_compact(fn); mb = _os.path.getsize(fn) / 1e6; _os.remove(fn)
            if mb > params.max_master_mb:
                before = (len(M.sc_d), len(M.sc_l), M.m.n_rows)
                M = _prune(M, last[0], last[1], empirical, fixed)
                warm = None
                keep = len(M.sc_d)
                while True:                                  # all cuts tight: drop the least-used scenarios
                    with tempfile.NamedTemporaryFile(suffix=".mps", delete=False) as tf:
                        fn = tf.name
                    M.m.write_mps_compact(fn); mb2 = _os.path.getsize(fn) / 1e6; _os.remove(fn)
                    if not params.prune_drop or mb2 <= params.max_master_mb or keep <= 2:
                        break
                    keep = max(2, int(keep * params.max_master_mb / mb2 * 0.9))
                    M = _prune(M, last[0], last[1], empirical, fixed, keep_max=keep)
                log(f"[{kind}] master {mb:.1f} MB > {params.max_master_mb} MB: pruned |O| {before[0]}/{before[1]} -> "
                    f"{len(M.sc_d)}/{len(M.sc_l)}, rows {before[2]} -> {M.m.n_rows}")
        tm = time.time()
        try:
            res, sol = M.solve(min(params.master_time, remaining), gap=mg, start=warm)
        except RuntimeError:
            # no incumbent within the per-master limit: retry once with a longer limit, else stop with what we have
            try:
                res, sol = M.solve(min(3 * params.master_time, max(remaining - 1.0, 1.0)), gap=mg, start=warm)
            except RuntimeError:
                if best is None:
                    raise
                status = "master_no_incumbent"
                break
        t_master = time.time() - tm
        t_master_total += t_master
        LB = max(LB, res.bound)
        last = (res.x, sol)
        ts = time.time()
        ub_true, new_d, new_l = _separate(M, res.x, sol, res.obj)
        t_sub_total += time.time() - ts
        if ub_true < UB:
            UB, best = ub_true, sol.copy()
        added = _add(M, new_d, new_l, cap) if gap_of() > params.gap else 0
        tp = time.time(); warm = None; pol_added = 0
        if do_polish and gap_of() > params.gap and remaining > 5:
            deadline = min(t0 + params.time_limit, tp + params.polish_time)
            sg = _sig(sol)
            worth = params.polish_window is None or not np.isfinite(UB) or ub_true <= (1 + params.polish_window) * UB
            if params.polish_mode == "exact" and not worth:
                pass                                       # cheap UB far above the incumbent: exact value not worth it
            elif params.polish_mode == "exact":
                if sg not in values:                       # exact value outside the master; the master is untouched
                    values[sg] = plan_value(M, sol, deadline)
                    if values[sg] < UB:
                        UB, best = values[sg], sol.copy()
            else:                                          # "lp": fixed-plan C&CG on the master (adds scenarios, MIP start)
                if sg not in values:
                    ub, xf, a = _polish(M, sol, deadline, cap)
                    values[sg] = ub; pol_added += a
                    if ub < UB:
                        UB, best = ub, sol.copy()
                    if _sig(best) == sg:
                        warm = xf
                if params.warm_start and warm is None and best is not None and time.time() < deadline:
                    ub, warm, a = _polish(M, best, deadline, cap)
                    pol_added += a; UB = min(UB, ub)
                if not params.warm_start or (warm is not None and len(warm) != M.m.n_vars):
                    warm = None
        t_pol = time.time() - tp; t_pol_total += t_pol
        gap = gap_of()
        hist.append(dict(iter=it, lb=float(LB), ub=float(UB), gap=float(gap), master_obj=float(res.obj),
                         n_bc=len(M.sc_d), n_down=len(M.sc_l), t_master=t_master, t_sub=time.time() - ts - t_pol,
                         t_polish=t_pol, t_total=elapsed0 + time.time() - t0, rows=M.m.n_rows, cols=M.m.n_vars,
                         master_gap=float(mg), warm=bool(getattr(M.m, "start_used", False))))
        log(f"[{kind}] it {it:3d}  LB {LB:12.2f}  UB {UB:12.2f}  gap {100 * gap:6.3f}%  "
            f"|O|={len(M.sc_d)}/{len(M.sc_l)}  master {t_master:5.1f}s (mg {100 * mg:.2f}%{' warm' if hist[-1]['warm'] else ''})"
            f"  polish {t_pol:5.1f}s  rows {M.m.n_rows}")
        if ck:
            _save_ck(ck, M, dict(LB=float(LB), UB=float(UB), hist=hist, elapsed=elapsed0 + time.time() - t0,
                                 best=best, values=values))
        if gap <= params.gap:
            status = "converged"; break
        if added + pol_added == 0:
            status = "stalled"       # separation returns known scenarios: numerically converged
            LB = max(LB, UB - 1e-6 * abs(UB)) if gap < 5 * params.gap else LB
            break
    if best is None:
        raise RuntimeError("no solution found")
    final = mean_allocation(inst, best) if not scheduling else best
    gap = max(0.0, gap_of())
    return Result(f"DRO-{kind}", final, float(UB), float(LB), float(gap), elapsed0 + time.time() - t0, status, downstream,
                  scheduling, history=hist,
                  stats=dict(iters=len(hist), n_bc=len(M.sc_d), n_down=len(M.sc_l), n_sb=M.fs.n_sb,
                             t_master=t_master_total, t_sub=t_sub_total, t_polish=t_pol_total, rows=M.m.n_rows,
                             cols=M.m.n_vars))
