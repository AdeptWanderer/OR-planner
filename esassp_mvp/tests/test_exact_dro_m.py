"""Exact DRO-M for exchangeable instances (esassp/exact_dro_m.py): every piece must be a valid bound of the model as
implemented (bounded multipliers, Prop. 5), tight where it is generated, and the solver must reproduce C&CG's optimum."""
import numpy as np
import pytest

from conftest import tiny
from esassp import Params, paper_instance, solve
from esassp.dro import _down_kelley
from esassp.exact_dro_m import (Dist, _KM, _two_point, bc_tables, check_exchangeable, complete, cut_at, dist_from_pool,
                                plan_from_y, solve_exact_dro_m, y_of)
from esassp.moment import wc_bc_mean


@pytest.fixture(scope="module")
def case10():
    return paper_instance("Case", 10, beds="(5,2)", cost=1, seed=1)


@pytest.fixture(scope="module")
def tables(case10):
    return bc_tables(case10, Params(), with_starts=True)


def _random_y(inst, rng, nd):
    """A random feasible patient-day incidence (respects the per-block slot count K)."""
    bmap = {(b.types[0], b.day): b for b in inst.blocks}
    y = np.zeros((inst.I, nd)); used = {}
    for i, s in enumerate(inst.surgeries):
        if rng.random() < 0.25:
            continue
        d = int(rng.integers(nd))
        b = bmap.get((s.type, d))
        if b is not None and used.get(b.id, 0) < b.K:
            used[b.id] = used.get(b.id, 0) + 1; y[i, d] = 1.0
    return y


def test_exchangeability_check(case10):
    check_exchangeable(case10)
    check_exchangeable(paper_instance("R", 70, beds="(10,7)", cost=1, seed=1))
    with pytest.raises(ValueError):
        check_exchangeable(tiny())


def test_table_is_exact_minimum_over_start_times(case10, tables):
    """W[b][n] equals the per-block moment worst case at the table's start times and is never above it at others."""
    W, starts = tables
    rng = np.random.default_rng(0)
    nd = max(b.day for b in case10.blocks) + 1
    for _ in range(5):
        y = _random_y(case10, rng, nd)
        sol = plan_from_y(case10, y, starts)
        cnt = np.bincount(sol.block[sol.block >= 0], minlength=case10.B)
        tab = sum(W[b][cnt[b]] for b in range(case10.B))
        assert wc_bc_mean(case10, sol, c_w=case10.costs.w) == pytest.approx(tab, rel=1e-7, abs=1e-4)
        for (b, k) in list(sol.start):                       # perturbed start times cannot beat the table
            sol.start[(b, k)] = min(sol.start[(b, k)] * 1.1 + 5.0, case10.blocks[b].length)
        assert wc_bc_mean(case10, sol, c_w=case10.costs.w) >= tab - 1e-4


def test_empty_block_costs_full_idle(case10, tables):
    W, _ = tables
    for b, blk in enumerate(case10.blocks):
        assert W[b][0] == pytest.approx(case10.costs.g * blk.length)


@pytest.mark.parametrize("mode", ["round", "ends"])
def test_completion_gives_exact_means_to_unscheduled(case10, mode):
    sched = np.zeros(case10.I, bool); sched[:3] = True
    w = np.array([0.4, 0.6]); lc = np.zeros((2, case10.I), int); lw = np.ones((2, case10.I), int)
    W_, LC, LW = complete(case10, sched, w, lc, lw, mode)
    assert W_.sum() == pytest.approx(1.0)
    for i in np.where(~sched)[0]:
        assert W_ @ LC[:, i] == pytest.approx(case10.mu_c[i], abs=1e-9)
        assert W_ @ LW[:, i] == pytest.approx(case10.mu_w[i], abs=1e-9)
        assert case10.lo_c[i] <= LC[:, i].min() and LC[:, i].max() <= case10.hi_c[i]
    np.testing.assert_array_equal(LC[:, :3], 0)                     # scheduled patients keep their joint values


def test_two_point():
    for mu, lo, hi in [(1.3, 0, 3), (2.0, 0, 3), (0.0, 0, 2)]:
        for mode in ("round", "ends"):
            a, b, q = _two_point(mu, lo, hi, mode)
            assert lo <= a <= b <= hi and (1 - q) * a + q * b == pytest.approx(mu)


def test_cuts_tight_at_own_plan_and_valid_elsewhere(case10, tables):
    """cut(y^k) = Kelley value at y^k (tight), and every cut <= the downstream value at other plans."""
    W, starts = tables
    nd = max(b.day for b in case10.blocks) + 1
    rng = np.random.default_rng(1)
    ys = [_random_y(case10, rng, nd) for _ in range(5)]
    vals, dists = [], []
    pool = []
    for y in ys:
        sol = plan_from_y(case10, y, starts)
        out = []
        v, _ = _down_kelley(_KM(case10, [sc for sc, _ in pool]), sol, 1e18, pool_out=out)
        pool += out
        ds, lpv = dist_from_pool(case10, sol.block >= 0, out)
        assert lpv == pytest.approx(v, rel=1e-3, abs=1.0)            # primal of the bounded dual = Kelley value
        for D in ds:
            for tie in ("lo", "hi"):
                h, _ = cut_at(case10, D, y, tie)
                assert h == pytest.approx(lpv, rel=1e-6, abs=1e-3)
        vals.append(v); dists.append(ds)
    for k, ds in enumerate(dists):
        for j, y in enumerate(ys):
            for D in ds:
                for tie in ("lo", "hi"):
                    h0, g = cut_at(case10, D, ys[k], tie)
                    lin = h0 + float((g * (y - ys[k])).sum())
                    assert lin <= vals[j] * (1 + 1e-4) + 1e-3, (k, j, D.tag, tie)


def test_y_roundtrip(case10, tables):
    _, starts = tables
    nd = max(b.day for b in case10.blocks) + 1
    y = _random_y(case10, np.random.default_rng(3), nd)
    np.testing.assert_array_equal(y_of(case10, plan_from_y(case10, y, starts), nd), y)


@pytest.mark.slow
def test_matches_ccg_optimum(case10):
    """Case-10 (5,2): C&CG (Algorithm 1) proves 186 709.63 (812 s); the exact solver must close on the same value."""
    r = solve_exact_dro_m(case10, Params(), time_limit=900, gap=1e-6, kelley_time=120, log=lambda s: None)
    assert r["gap"] <= 1e-5
    assert r["ub"] == pytest.approx(186709.63, abs=0.05)
    assert r["lb"] <= 186709.63 + 0.05


def test_matches_ccg_optimum_case5():
    """Case-5 (5,2): C&CG converges to 193 988.80; the exact solver closes on the same plan value."""
    inst = paper_instance("Case", 5, beds="(5,2)", cost=1, seed=1)
    r = solve_exact_dro_m(inst, Params(), time_limit=300, gap=1e-6, kelley_time=60, log=lambda s: None)
    c = solve(inst, "DRO-M", Params(time_limit=300, gap=1e-6, threads=1))
    assert c.status == "converged"
    assert r["gap"] <= 1e-5 and r["ub"] == pytest.approx(c.objective, rel=1e-6)
