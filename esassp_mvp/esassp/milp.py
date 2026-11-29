"""Tiny MILP modelling layer over HiGHS (highspy).  Variables/rows are accumulated in numpy-friendly lists and
passed to HiGHS in one call; solves return primal values, objective and the *dual bound* (valid lower bound)."""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

import highspy
import numpy as np

INF = highspy.kHighsInf
_THREADS: Optional[int] = None      # HiGHS' global scheduler can only be initialised once per process


def set_threads(n: int) -> None:
    """Call before the first solve; later calls with another value are ignored (HiGHS limitation)."""
    global _THREADS
    if _THREADS is None:
        _THREADS = int(n)
Terms = Union[Dict[int, float], Sequence[Tuple[int, float]]]


@dataclass
class MilpResult:
    status: str
    obj: float
    bound: float
    x: Optional[np.ndarray]
    time: float
    gap: float

    @property
    def ok(self) -> bool:
        return self.x is not None

    def __getitem__(self, j):
        return self.x[j]


class Model:
    def __init__(self):
        self.lb: List[float] = []; self.ub: List[float] = []; self.cost: List[float] = []
        self.integer: List[bool] = []; self.names: List[str] = []
        self._r_start = [0]; self._r_idx: List[int] = []; self._r_val: List[float] = []
        self._r_lo: List[float] = []; self._r_hi: List[float] = []

    # ------------------------------------------------------------ building
    @property
    def n_vars(self) -> int: return len(self.lb)
    @property
    def n_rows(self) -> int: return len(self._r_lo)

    def var(self, lb: float = 0.0, ub: float = INF, obj: float = 0.0, integer: bool = False, name: str = "") -> int:
        self.lb.append(lb); self.ub.append(ub); self.cost.append(obj); self.integer.append(integer); self.names.append(name)
        return len(self.lb) - 1

    def binary(self, obj: float = 0.0, name: str = "") -> int:
        return self.var(0.0, 1.0, obj, True, name)

    def add(self, terms: Terms, lo: float = -INF, hi: float = INF) -> int:
        items = terms.items() if isinstance(terms, dict) else terms
        acc: Dict[int, float] = {}
        for j, c in items:
            acc[j] = acc.get(j, 0.0) + c
        for j, c in acc.items():
            if c != 0.0:
                self._r_idx.append(j); self._r_val.append(c)
        self._r_start.append(len(self._r_idx)); self._r_lo.append(lo); self._r_hi.append(hi)
        return len(self._r_lo) - 1

    def set_obj(self, j: int, c: float):
        self.cost[j] = c

    def fix(self, j: int, v: float):
        self.lb[j] = v; self.ub[j] = v

    # ------------------------------------------------------------ checking
    def violation(self, x: Sequence[float]) -> float:
        """Largest bound / row violation of a full primal vector (integrality included); 0 = feasible."""
        x = np.asarray(x, float)
        if len(x) != self.n_vars:
            return float("inf")
        lb, ub = np.asarray(self.lb), np.asarray(self.ub)
        v = max(0.0, float(np.max(lb - x, initial=0.0)), float(np.max(x - ub, initial=0.0)))
        integ = np.asarray(self.integer, bool)
        if integ.any():
            v = max(v, float(np.max(np.abs(x[integ] - np.round(x[integ])), initial=0.0)))
        start = np.asarray(self._r_start); idx = np.asarray(self._r_idx, int); val = np.asarray(self._r_val)
        act = np.add.reduceat(val * x[idx], start[:-1]) if len(idx) else np.zeros(self.n_rows)
        act[start[:-1] == start[1:]] = 0.0                     # empty rows (reduceat quirk)
        lo, hi = np.asarray(self._r_lo), np.asarray(self._r_hi)
        v = max(v, float(np.max(lo - act, initial=0.0)), float(np.max(act - hi, initial=0.0)))
        return v

    # ------------------------------------------------------------ export
    def to_highs_lp(self, bounds: Optional[Dict[int, Tuple[float, float]]] = None):
        lp = highspy.HighsLp()
        lp.num_col_, lp.num_row_ = self.n_vars, self.n_rows
        lp.col_cost_ = np.asarray(self.cost, float)
        cl, cu = np.asarray(self.lb, float), np.asarray(self.ub, float)
        if bounds:
            cl, cu = cl.copy(), cu.copy()
            for j, (a, b) in bounds.items():
                cl[j], cu[j] = a, b
        lp.col_lower_ = cl; lp.col_upper_ = cu
        lp.row_lower_ = np.asarray(self._r_lo, float); lp.row_upper_ = np.asarray(self._r_hi, float)
        lp.a_matrix_.format_ = highspy.MatrixFormat.kRowwise
        lp.a_matrix_.start_ = np.asarray(self._r_start, np.int32)
        lp.a_matrix_.index_ = np.asarray(self._r_idx, np.int32)
        lp.a_matrix_.value_ = np.asarray(self._r_val, float)
        if any(self.integer):
            lp.integrality_ = [highspy.HighsVarType.kInteger if z else highspy.HighsVarType.kContinuous for z in self.integer]
        return lp

    def write_mps(self, path: str) -> None:
        """Free-format MPS with columns named c0..c{n-1} and rows r0..r{m-1} (for external solvers, e.g. CPLEX on NEOS)."""
        h = highspy.Highs(); h.setOptionValue("output_flag", False)
        lp = self.to_highs_lp()
        lp.col_names_ = [f"c{j}" for j in range(self.n_vars)]
        lp.row_names_ = [f"r{i}" for i in range(self.n_rows)]
        h.passModel(lp)
        h.writeModel(str(path))

    def write_mps_compact(self, path: str) -> None:
        """Compact free MPS (columns c<j>, rows r<i>, two entries per COLUMNS line, %.12g numbers): about half the size
        of HiGHS' writer -- NEOS limits uploads to 16 MB.  Rows with no finite side are dropped (free rows)."""
        n, m = self.n_vars, self.n_rows
        lo, hi = np.asarray(self._r_lo, float), np.asarray(self._r_hi, float)
        keep = np.isfinite(lo) | np.isfinite(hi)
        start = np.asarray(self._r_start); idx = np.asarray(self._r_idx, int); val = np.asarray(self._r_val, float)
        cols: List[List[Tuple[int, float]]] = [[] for _ in range(n)]
        for i in range(m):
            if keep[i]:
                for k in range(start[i], start[i + 1]):
                    cols[idx[k]].append((i, val[k]))
        g = lambda v: format(float(v), ".12g")
        out = ["NAME m", "ROWS", " N obj"]
        rng = []
        for i in range(m):
            if not keep[i]:
                continue
            a, b = lo[i], hi[i]
            if np.isfinite(a) and np.isfinite(b):
                out.append(f" E r{i}" if a == b else f" G r{i}")
                if a != b:
                    rng.append((i, b - a))
            elif np.isfinite(a):
                out.append(f" G r{i}")
            else:
                out.append(f" L r{i}")
        out.append("COLUMNS")
        intmode = False
        for j in range(n):
            if self.integer[j] != intmode:
                out.append(f" M{j} 'MARKER' '{'INTORG' if self.integer[j] else 'INTEND'}'")
                intmode = self.integer[j]
            ent = ([("obj", self.cost[j])] if self.cost[j] != 0.0 else []) + [(f"r{i}", v) for i, v in cols[j]]
            if not ent:
                ent = [("obj", 0.0)]
            for k in range(0, len(ent), 2):
                out.append(f" c{j} " + " ".join(f"{r} {g(v)}" for r, v in ent[k:k + 2]))
        if intmode:
            out.append(f" M{n} 'MARKER' 'INTEND'")
        out.append("RHS")
        for i in range(m):
            if not keep[i]:
                continue
            r = lo[i] if np.isfinite(lo[i]) else hi[i]
            if r != 0.0:
                out.append(f" rhs r{i} {g(r)}")
        if rng:
            out.append("RANGES")
            out += [f" rng r{i} {g(w)}" for i, w in rng]
        out.append("BOUNDS")
        for j in range(n):
            a, b = self.lb[j], self.ub[j]
            if a == b:
                out.append(f" FX bnd c{j} {g(a)}"); continue
            if not np.isfinite(a):
                out.append(f" MI bnd c{j}")
            elif a != 0.0:
                out.append(f" LO bnd c{j} {g(a)}")
            if np.isfinite(b):
                out.append(f" UP bnd c{j} {g(b)}")
            elif self.integer[j]:
                out.append(f" PL bnd c{j}")              # integer column without upper bound: not binary
        out.append("ENDATA")
        with open(path, "w") as f:
            f.write("\n".join(out) + "\n")

    # ------------------------------------------------------------ solving
    def solve(self, time_limit: float = 60.0, gap: float = 1e-4, threads: int = 1, log: bool = False, abs_gap: float = 1e-6,
              start: Optional[Sequence[float]] = None, bounds: Optional[Dict[int, Tuple[float, float]]] = None,
              presolve: Optional[str] = None) -> MilpResult:
        """``start``: a *complete* primal vector used as MIP start (rejected unless it is feasible to 1e-6 -- a partial
        hint was once accepted by HiGHS as an invalid incumbent).  ``bounds``: temporary {col: (lb, ub)} overrides."""
        h = highspy.Highs()
        h.setOptionValue("output_flag", bool(log))
        global _THREADS
        if _THREADS is None:
            _THREADS = int(threads)
        h.setOptionValue("threads", _THREADS)
        h.setOptionValue("time_limit", float(max(time_limit, 0.05)))
        h.setOptionValue("mip_rel_gap", float(gap))
        h.setOptionValue("mip_abs_gap", float(abs_gap))
        if presolve is not None:
            h.setOptionValue("presolve", presolve)
        lp = highspy.HighsLp()
        n, m = self.n_vars, self.n_rows
        lp.num_col_, lp.num_row_ = n, m
        lp.col_cost_ = np.asarray(self.cost, float)
        cl, cu = np.asarray(self.lb, float), np.asarray(self.ub, float)
        if bounds:
            cl, cu = cl.copy(), cu.copy()
            for j, (a, b) in bounds.items():
                cl[j], cu[j] = a, b
        lp.col_lower_ = cl; lp.col_upper_ = cu
        lp.row_lower_ = np.asarray(self._r_lo, float); lp.row_upper_ = np.asarray(self._r_hi, float)
        lp.a_matrix_.format_ = highspy.MatrixFormat.kRowwise
        lp.a_matrix_.start_ = np.asarray(self._r_start, np.int32)
        lp.a_matrix_.index_ = np.asarray(self._r_idx, np.int32)
        lp.a_matrix_.value_ = np.asarray(self._r_val, float)
        if any(self.integer):
            lp.integrality_ = [highspy.HighsVarType.kInteger if z else highspy.HighsVarType.kContinuous for z in self.integer]
        h.passModel(lp)
        self.start_used = False
        if start is not None and not bounds and self.violation(start) <= 1e-6:
            hs = highspy.HighsSolution()
            hs.col_value = [float(v) for v in start]
            hs.value_valid = True
            self.start_used = h.setSolution(hs) == highspy.HighsStatus.kOk
        t0 = time.time()
        h.run()
        dt = time.time() - t0
        st = h.modelStatusToString(h.getModelStatus())
        info = h.getInfo()
        has = info.primal_solution_status == 2
        x = np.array(h.getSolution().col_value) if has else None
        if any(self.integer):
            obj = info.objective_function_value if has else float("inf")
            bound = info.mip_dual_bound if np.isfinite(info.mip_dual_bound) else -float("inf")
            g = info.mip_gap if has else float("inf")
        else:
            obj = info.objective_function_value if has else float("inf")
            bound = obj if has else -float("inf"); g = 0.0
        if self.start_used and has and abs(obj - float(np.dot(lp.col_cost_, x))) > 1e-6 * max(1.0, abs(obj)):
            # HiGHS 1.16: an accepted MIP start is evaluated "in the reduced space" (after presolve) and can get an
            # objective below c.x; HiGHS then prunes with that wrong value and its dual bound is NOT valid (seen: C&CG
            # converging to a worse plan).  Discard the run and solve again without the start.
            self.n_bad_start = getattr(self, "n_bad_start", 0) + 1
            r = self.solve(time_limit=max(time_limit - dt, 1.0), gap=gap, threads=threads, log=log, abs_gap=abs_gap,
                           presolve=presolve)
            r.time += dt
            return r
        return MilpResult(st, float(obj), float(bound), x, dt, float(g))
