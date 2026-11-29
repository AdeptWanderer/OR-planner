import numpy as np
import pytest

from esassp.milp import INF, Model


def test_simple_lp():
    m = Model(); x = m.var(0, 10, -1); y = m.var(0, 10, -2)
    m.add({x: 1, y: 1}, hi=6); m.add({x: 1, y: -1}, lo=-2)
    r = m.solve()
    assert r.ok and r.obj == pytest.approx(-(2 + 2 * 4)) and r.x[y] == pytest.approx(4.0)


def test_knapsack_milp_optimal():
    w, v, cap = [3, 4, 5, 9, 4], [3, 4, 4, 10, 4], 11
    m = Model(); xs = [m.binary(-vi) for vi in v]
    m.add({x: wi for x, wi in zip(xs, w)}, hi=cap)
    r = m.solve(gap=0)
    best = max(sum(vi for vi, b in zip(v, bits) if b) for bits in __import__("itertools").product([0, 1], repeat=5)
               if sum(wi for wi, b in zip(w, bits) if b) <= cap)
    assert -r.obj == pytest.approx(best) and r.gap == 0 and r.bound == pytest.approx(r.obj)


def test_equality_fix_and_bounds():
    m = Model(); x = m.var(0, 5, 1); y = m.var(-3, 3, 1)
    m.add({x: 1, y: 1}, 2, 2); m.fix(y, -1)
    r = m.solve()
    assert r.x[y] == pytest.approx(-1) and r.x[x] == pytest.approx(3)


def test_infeasible_returns_not_ok():
    m = Model(); x = m.var(0, 1, 1); m.add({x: 1}, lo=2)
    assert not m.solve().ok


def test_duplicate_terms_are_summed_and_zero_dropped():
    m = Model(); x = m.var(0, 10, 1)
    m.add([(x, 1.0), (x, 1.0), (x, -2.0)], hi=1)          # 0*x <= 1 : harmless
    m.add([(x, 1.0), (x, 1.0)], lo=4)
    assert m.solve().x[x] == pytest.approx(2.0)


def test_row_and_var_counts():
    m = Model(); a = m.var(); b = m.binary(); m.add({a: 1, b: 1}, hi=1)
    assert m.n_vars == 2 and m.n_rows == 1


def test_set_obj_and_negative_lower_bounds():
    m = Model(); x = m.var(-INF, INF, 0); m.add({x: 1}, lo=-4, hi=4); m.set_obj(x, 1)
    assert m.solve().x[x] == pytest.approx(-4)


def test_dual_bound_valid_when_time_limited():
    rng = np.random.default_rng(0)
    n = 40
    m = Model(); xs = [m.binary(-float(rng.integers(5, 30))) for _ in range(n)]
    for _ in range(10):
        m.add({x: float(rng.integers(3, 20)) for x in xs}, hi=100)
    r = m.solve(time_limit=1, gap=0)
    assert r.ok and r.bound <= r.obj + 1e-6


def test_set_threads_idempotent():
    from esassp.milp import set_threads
    set_threads(2); set_threads(3)
    m = Model(); x = m.binary(-1)
    assert m.solve().ok


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_compact_mps_round_trip_gives_same_optimum(seed, tmp_path):
    """The compact MPS (used for NEOS, 16 MB upload limit) read back by HiGHS has the same optimum as the model."""
    import highspy
    from conftest import tiny
    from esassp import Params
    from esassp.sp import build_sp
    inst = tiny(seed, 7)
    m, fs, N = build_sp(inst, Params(n_scenarios=4, seed=seed))
    ref = m.solve(gap=1e-9, time_limit=60)
    f = str(tmp_path / "m.mps")
    m.write_mps_compact(f)
    h = highspy.Highs(); h.setOptionValue("output_flag", False); h.setOptionValue("mip_rel_gap", 1e-9)
    h.readModel(f); h.run()
    assert h.getInfo().objective_function_value == pytest.approx(ref.obj, rel=1e-7, abs=1e-6)


def test_compact_mps_bounds_ranges_and_integers(tmp_path):
    import highspy
    m = Model()
    a = m.var(-INF, 4.0, 1.0)            # free below
    b = m.var(2.0, 2.0, 1.0)             # fixed
    c = m.var(0.0, INF, 1.0, integer=True)
    d = m.binary(-5.0)
    m.add({a: 1.0, c: 1.0}, lo=-3.0, hi=7.0)   # ranged row
    m.add({a: 1.0, d: 2.0}, lo=1.0, hi=1.0)    # equality
    m.add({c: 1.0, d: 1.0}, lo=1.5)            # >=
    ref = m.solve(gap=0)
    f = str(tmp_path / "x.mps"); m.write_mps_compact(f)
    h = highspy.Highs(); h.setOptionValue("output_flag", False); h.readModel(f); h.run()
    assert h.getInfo().objective_function_value == pytest.approx(ref.obj, abs=1e-9)
    lp = h.getLp()
    assert lp.col_lower_[1] == lp.col_upper_[1] == 2.0 and lp.col_upper_[2] >= 1e20
