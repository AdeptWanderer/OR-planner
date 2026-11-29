"""C&CG accelerations: plan polishing (exact UB + complete MIP start), per-sample DRO-W cuts, adaptive master gap,
checkpoint / resume, and the MILP layer's start / bound-override / violation helpers.  Every acceleration must leave
the optimum unchanged and the bounds valid."""
import dataclasses
import os

import numpy as np
import pytest

from conftest import FASTP, tiny
from esassp import sample_scenarios
from esassp.dro import DROMaster, _polish, _sig, solve_dro
from esassp.milp import Model
from esassp.moment import wc_bc_mean

VARIANTS = [dict(polish=False, w_cuts="all"), dict(polish=False, w_cuts="own"),
            dict(polish=True, w_cuts="all"), dict(polish=True, w_cuts="own"),
            dict(polish=True, polish_mode="lp", w_cuts="own"),
            dict(polish=True, polish_mode="lp", warm_start=True, w_cuts="own")]


# ------------------------------------------------------------------ MILP layer
def _knap():
    m = Model()
    a, b = m.binary(-3.0), m.binary(-2.0)
    c = m.var(0, 5, -1.0)
    m.add({a: 2, b: 2, c: 1}, hi=3.0)
    return m, (a, b, c)


def test_violation_zero_for_feasible_and_positive_for_infeasible():
    m, (a, b, c) = _knap()
    assert m.violation([1, 0, 1]) == 0.0
    assert m.violation([1, 1, 0]) == pytest.approx(1.0)        # row 4 > 3
    assert m.violation([0.5, 0, 0]) == pytest.approx(0.5)      # integrality
    assert m.violation([0, 0, 6]) >= 1.0                        # bound
    assert m.violation([0, 0]) == float("inf")                  # wrong length


def test_violation_handles_empty_rows():
    m = Model(); x = m.var(0, 1)
    m.add({}, lo=-1.0, hi=1.0); m.add({x: 1.0}, lo=0.5)
    assert m.violation([1.0]) == 0.0 and m.violation([0.0]) == pytest.approx(0.5)


def test_feasible_start_is_used_and_optimum_unchanged():
    m, _ = _knap()
    r0 = m.solve(gap=0)
    r1 = m.solve(gap=0, start=[0, 1, 1])
    assert m.start_used
    assert r1.obj == pytest.approx(r0.obj) == pytest.approx(-4.0)


def test_infeasible_or_partial_start_is_ignored():
    m, _ = _knap()
    m.solve(gap=0, start=[1, 1, 1]); assert not m.start_used
    m.solve(gap=0, start=[1, 0]); assert not m.start_used


def test_bounds_override_is_temporary():
    m, (a, b, c) = _knap()
    r = m.solve(gap=0, bounds={a: (0.0, 0.0)})
    assert r.x[a] == pytest.approx(0.0)
    assert m.lb[a] == 0.0 and m.ub[a] == 1.0
    assert m.solve(gap=0).obj == pytest.approx(-4.0)


def test_reported_objective_always_equals_c_dot_x():
    """Guard against the HiGHS 1.16 bad-start behaviour (start returned unchanged with a wrong objective)."""
    inst = tiny(1, 8)
    seen = []
    orig = Model.solve

    def spy(self, *a, **k):
        r = orig(self, *a, **k)
        if r.x is not None:
            seen.append((r.obj, float(np.dot(self.cost, r.x))))
        return r
    import esassp.milp as ML
    try:
        ML.Model.solve = spy
        solve_dro(inst, "W", dataclasses.replace(FASTP, polish=True))
    finally:
        ML.Model.solve = orig
    assert seen and all(abs(o - cx) <= 1e-6 * max(1, abs(cx)) for o, cx in seen)


# ------------------------------------------------------------------ same optimum under every variant
@pytest.mark.parametrize("seed", [1, 2, 3])
@pytest.mark.parametrize("kind", ["M", "W"])
def test_all_variants_reach_the_same_optimum(kind, seed):
    inst = tiny(seed, 8)
    vals = []
    for v in VARIANTS:
        r = solve_dro(inst, kind, dataclasses.replace(FASTP, **v))
        assert r.status in ("converged", "stalled"), (v, r.status)
        assert r.lower_bound <= r.objective + 1e-5 * abs(r.objective)
        vals.append(r.objective)
    assert max(vals) - min(vals) <= 1e-4 * abs(vals[0]), vals


@pytest.mark.parametrize("kind", ["M", "W"])
def test_polish_variant_bounds_valid_every_iteration(kind):
    inst = tiny(4, 9)
    r = solve_dro(inst, kind, dataclasses.replace(FASTP, polish=True))
    opt = solve_dro(inst, kind, dataclasses.replace(FASTP, polish=False)).objective
    for h in r.history:
        assert h["lb"] <= opt + 1e-5 * abs(opt)
        assert h["ub"] >= opt - 1e-5 * abs(opt)
        assert h["lb"] <= h["ub"] + 1e-5 * abs(h["ub"])


def test_polish_value_of_a_plan_equals_moment_lp_without_downstream():
    """_polish on a fixed plan returns its exact DRO-M value (BC part = moment LP)."""
    inst = tiny(5, 7)
    p = dataclasses.replace(FASTP, polish=False)
    r = solve_dro(inst, "M", p, downstream=False)
    sol = r.solution
    M = DROMaster(inst, p, "M", downstream=False)
    from esassp.evaluate import nominal_scenario, first_stage_cost
    M.add_bc_scenario(nominal_scenario(inst).d[0])
    import time
    ub, xfull, _ = _polish(M, sol, time.time() + 30, 1)
    exact = first_stage_cost(inst, sol) + wc_bc_mean(inst, sol)
    assert ub == pytest.approx(exact, rel=1e-6)
    assert xfull is not None and M.m.violation(xfull) <= 1e-6


def test_polish_start_vector_is_feasible_for_the_master():
    inst = tiny(6, 8)
    p = dataclasses.replace(FASTP, polish=False)
    sol = solve_dro(inst, "W", p).solution
    emp = sample_scenarios(inst, p.n_scenarios, np.random.default_rng(p.seed))
    M = DROMaster(inst, p, "W", empirical=emp)
    from esassp.evaluate import nominal_scenario
    nom = nominal_scenario(inst)
    M.add_bc_scenario(nom.d[0]); M.add_down_scenario(nom.lc[0], nom.lw[0])
    import time
    ub, xfull, added = _polish(M, sol, time.time() + 30, 3)
    assert xfull is not None and len(xfull) == M.m.n_vars and M.m.violation(xfull) <= 1e-6
    assert np.isfinite(ub)


def test_own_cuts_master_is_smaller_than_all_cuts():
    inst = tiny(2, 8)
    big = solve_dro(inst, "W", dataclasses.replace(FASTP, polish=False, w_cuts="all", n_scenarios=6))
    small = solve_dro(inst, "W", dataclasses.replace(FASTP, polish=False, w_cuts="own", n_scenarios=6))
    assert small.objective == pytest.approx(big.objective, rel=1e-5)
    rows_per_sc_big = big.stats["rows"] / max(1, big.stats["n_bc"] + big.stats["n_down"])
    rows_per_sc_small = small.stats["rows"] / max(1, small.stats["n_bc"] + small.stats["n_down"])
    assert rows_per_sc_small <= rows_per_sc_big + 1e-9


def test_existing_scenario_gets_only_missing_cuts():
    inst = tiny(1, 6)
    p = dataclasses.replace(FASTP, n_scenarios=3)
    emp = sample_scenarios(inst, 3, np.random.default_rng(1))
    M = DROMaster(inst, p, "W", empirical=emp)
    d = inst.mu_d.copy()
    assert M.add_bc_scenario(d, [0])
    r0 = M.m.n_rows
    assert not M.add_bc_scenario(d, [0])                     # nothing new
    assert M.m.n_rows == r0
    assert M.add_bc_scenario(d, [0, 2])                      # only n = 2 added
    assert M.m.n_rows == r0 + inst.B and M.bc_cuts[0] == {0, 2} and len(M.sc_d) == 1


def test_dro_m_duplicate_scenario_not_added():
    inst = tiny(1, 6)
    M = DROMaster(inst, FASTP, "M")
    assert M.add_bc_scenario(inst.mu_d.copy())
    assert not M.add_bc_scenario(inst.mu_d.copy())
    assert M.add_down_scenario(inst.mu_c.round(), inst.mu_w.round())
    assert not M.add_down_scenario(inst.mu_c.round(), inst.mu_w.round())


def test_plan_bounds_fix_exactly_the_plan():
    inst = tiny(3, 7)
    sol = solve_dro(inst, "M", dataclasses.replace(FASTP, polish=False)).solution
    M = DROMaster(inst, FASTP, "M")
    bd = M.plan_bounds(sol)
    ones = [key for key, j in M.fs.x.items() if bd[j][0] == 1.0]
    assert len(ones) == int((sol.block >= 0).sum())
    assert all(sol.block[i] == b and sol.pos[i] == k for i, b, k in ones)
    assert all(bd[M.fs.xp[i]][0] == float(sol.block[i] < 0) for i in range(inst.I))


def test_signature_distinguishes_plans():
    inst = tiny(3, 7)
    sol = solve_dro(inst, "M", dataclasses.replace(FASTP, polish=False)).solution
    s2 = sol.copy(); s2.start[next(iter(s2.start))] += 1.0
    assert _sig(sol) == _sig(sol.copy()) and _sig(sol) != _sig(s2)


# ------------------------------------------------------------------ checkpoint / resume
@pytest.mark.parametrize("kind", ["M", "W"])
def test_interrupted_then_resumed_equals_uninterrupted(kind, tmp_path):
    inst = tiny(2, 9)
    full = solve_dro(inst, kind, dataclasses.replace(FASTP))
    ck = str(tmp_path / f"ck_{kind}.pkl")
    part = solve_dro(inst, kind, dataclasses.replace(FASTP, checkpoint=ck, max_iter=1))
    assert os.path.exists(ck) and len(part.history) == 1
    res = solve_dro(inst, kind, dataclasses.replace(FASTP, checkpoint=ck))
    assert res.objective == pytest.approx(full.objective, rel=1e-5)
    assert res.status in ("converged", "stalled")
    assert res.history[0] == part.history[0]                 # history continues
    assert [h["iter"] for h in res.history] == list(range(1, len(res.history) + 1))
    assert res.time >= part.time


def test_checkpoint_of_other_run_is_rejected(tmp_path):
    ck = str(tmp_path / "ck.pkl")
    solve_dro(tiny(2, 8), "M", dataclasses.replace(FASTP, checkpoint=ck, max_iter=1))
    with pytest.raises(ValueError):
        solve_dro(tiny(2, 8), "W", dataclasses.replace(FASTP, checkpoint=ck))


def test_checkpoint_bounds_are_monotone_across_resumes(tmp_path):
    inst = tiny(7, 9)
    ck = str(tmp_path / "ck.pkl")
    lbs, ubs = [], []
    for _ in range(4):
        r = solve_dro(inst, "W", dataclasses.replace(FASTP, checkpoint=ck, max_iter=len(lbs) + 1))
        lbs.append(r.lower_bound); ubs.append(r.objective)
        if r.status in ("converged", "stalled"):
            break
    assert all(b >= a - 1e-6 for a, b in zip(lbs, lbs[1:]))
    assert all(b <= a + 1e-6 for a, b in zip(ubs, ubs[1:]))


def test_adaptive_master_gap_never_above_configured():
    inst = tiny(2, 9)
    r = solve_dro(inst, "M", dataclasses.replace(FASTP, master_gap=0.05, gap=1e-4))
    mgs = [h["master_gap"] for h in r.history]
    assert all(g <= 0.05 + 1e-12 for g in mgs)
    assert all(g >= 0.5e-4 - 1e-12 for g in mgs)


def test_down_kelley_equals_full_master_polish():
    """Kelley on the tiny LOS LP gives the same plan value as the full-master polishing loop."""
    import time
    from esassp.dro import _down_kelley
    from esassp.evaluate import nominal_scenario
    inst = tiny(3, 8, beds=((1, 1), (1, 1)))
    p = dataclasses.replace(FASTP, polish=False)
    sol = solve_dro(inst, "M", p).solution
    ref = solve_dro(inst, "M", p, fixed=sol).objective
    M = DROMaster(inst, p, "M")
    nom = nominal_scenario(inst)
    M.add_bc_scenario(nom.d[0]); M.add_down_scenario(nom.lc[0], nom.lw[0])
    v, binding = _down_kelley(M, sol, time.time() + 30)
    assert binding and np.isfinite(v)
    ub, xfull, _ = _polish(M, sol, time.time() + 60, 1)
    assert ub == pytest.approx(ref, rel=1e-6)


def test_down_kelley_value_is_upper_bound_of_down_part():
    import time
    from esassp.dro import _down_kelley
    from esassp.evaluate import nominal_scenario
    from esassp.moment import wc_down_mean
    inst = tiny(2, 5, beds=((1, 1), (1, 1)))
    p = dataclasses.replace(FASTP, polish=False)
    sol = solve_dro(inst, "M", p).solution
    M = DROMaster(inst, p, "M")
    nom = nominal_scenario(inst)
    M.add_down_scenario(nom.lc[0], nom.lw[0])
    v, _ = _down_kelley(M, sol, time.time() + 30)
    assert v == pytest.approx(wc_down_mean(inst, sol), rel=1e-6, abs=1e-6)


# ------------------------------------------------------------------ exact plan values outside the master
@pytest.mark.parametrize("seed", [1, 2, 4])
@pytest.mark.parametrize("kind", ["M", "W"])
def test_plan_value_equals_fixed_plan_cng(kind, seed):
    """plan_value (moment LPs + Kelley / 1-D cutting planes) == fixed-plan C&CG value, for any plan."""
    import time
    from esassp.dro import plan_value
    inst = tiny(seed, 8)
    p = dataclasses.replace(FASTP, polish=False)
    sol = solve_dro(inst, kind, p).solution
    emp = sample_scenarios(inst, p.n_scenarios, np.random.default_rng(p.seed)) if kind == "W" else None
    ref = solve_dro(inst, kind, p, fixed=sol, empirical=emp).objective
    M = DROMaster(inst, p, kind, empirical=emp)
    from esassp.evaluate import nominal_scenario
    nom = nominal_scenario(inst); M.add_down_scenario(nom.lc[0], nom.lw[0])
    assert plan_value(M, sol, time.time() + 60) == pytest.approx(ref, rel=1e-5)


@pytest.mark.parametrize("kind", ["M", "W"])
def test_plan_value_leaves_master_untouched(kind):
    import time
    from esassp.dro import plan_value
    inst = tiny(3, 8)
    p = dataclasses.replace(FASTP, polish=False)
    sol = solve_dro(inst, kind, p).solution
    emp = sample_scenarios(inst, p.n_scenarios, np.random.default_rng(p.seed))
    M = DROMaster(inst, p, kind, empirical=emp)
    from esassp.evaluate import nominal_scenario
    nom = nominal_scenario(inst); M.add_bc_scenario(nom.d[0]); M.add_down_scenario(nom.lc[0], nom.lw[0])
    rows, cols, nd, nl = M.m.n_rows, M.m.n_vars, len(M.sc_d), len(M.sc_l)
    plan_value(M, sol, time.time() + 60)
    assert (M.m.n_rows, M.m.n_vars, len(M.sc_d), len(M.sc_l)) == (rows, cols, nd, nl)


def test_min_convex_1d_finds_minimum_of_piecewise_linear():
    import time
    from esassp.dro import _min_convex_1d
    f = lambda x: (max(3 - 2 * x, 0.5 * x - 2, 1.0 + 0.1 * x),
                   -2.0 if 3 - 2 * x >= max(0.5 * x - 2, 1 + 0.1 * x) else (0.5 if 0.5 * x - 2 >= 1 + 0.1 * x else 0.1))
    v, x, lb = _min_convex_1d(f, 0.0, 20.0, time.time() + 10)
    # minimum where 3 - 2x = 1 + 0.1x  ->  x = 2/2.1
    assert x == pytest.approx(2 / 2.1, rel=1e-6) and v == pytest.approx(1 + 0.1 * 2 / 2.1, rel=1e-6)
    assert lb <= v + 1e-9


def test_seed_plan_sets_initial_upper_bound():
    inst = tiny(2, 8)
    p = dataclasses.replace(FASTP, polish=False)
    r0 = solve_dro(inst, "W", p)
    r1 = solve_dro(inst, "W", dataclasses.replace(FASTP, seed_plans=[r0.solution], max_iter=1))
    assert r1.history[0]["ub"] <= r0.objective + 1e-6 * abs(r0.objective)


def test_init_lb_is_respected_and_still_valid():
    inst = tiny(2, 8)
    opt = solve_dro(inst, "M", dataclasses.replace(FASTP, polish=False)).objective
    r = solve_dro(inst, "M", dataclasses.replace(FASTP, init_lb=0.9 * opt, max_iter=1))
    assert r.history[0]["lb"] >= 0.9 * opt - 1e-9


def test_polish_window_keeps_optimum():
    inst = tiny(2, 8)
    a = solve_dro(inst, "W", dataclasses.replace(FASTP))
    b = solve_dro(inst, "W", dataclasses.replace(FASTP, polish_window=0.0))
    assert b.objective == pytest.approx(a.objective, rel=1e-5)


@pytest.mark.parametrize("kind", ["M", "W"])
def test_pruning_keeps_optimum_and_valid_bounds(kind):
    """Forcing a prune before every master solve (tiny size limit) must not change the optimum or break the bounds."""
    inst = tiny(3, 8)
    ref = solve_dro(inst, kind, dataclasses.replace(FASTP)).objective
    r = solve_dro(inst, kind, dataclasses.replace(FASTP, max_master_mb=1e-6, max_iter=200))
    assert r.objective == pytest.approx(ref, rel=1e-5)
    assert all(h["lb"] <= ref + 1e-5 * abs(ref) for h in r.history)


def test_prune_keeps_only_tight_cuts_and_nominal():
    import time
    from esassp.dro import _prune
    from esassp.evaluate import nominal_scenario
    inst = tiny(2, 8)
    p = dataclasses.replace(FASTP, polish=False)
    emp = sample_scenarios(inst, p.n_scenarios, np.random.default_rng(p.seed))
    M = DROMaster(inst, p, "W", empirical=emp)
    nom = nominal_scenario(inst); M.add_bc_scenario(nom.d[0]); M.add_down_scenario(nom.lc[0], nom.lw[0])
    for k in range(4):
        M.add_bc_scenario(inst.lo_d + (inst.hi_d - inst.lo_d) * (k + 1) / 5.0)
    res, sol = M.solve(30)
    M2 = _prune(M, res.x, sol, emp, None)
    assert 1 <= len(M2.sc_d) <= len(M.sc_d) and np.allclose(M2.sc_d[0], M.sc_d[0])
    r2, _ = M2.solve(30)
    assert r2.bound <= res.obj + 1e-6 * abs(res.obj)       # a relaxation of the unpruned master


def test_prune_keep_max_caps_scenarios_and_keeps_nominal():
    from esassp.dro import _prune
    from esassp.evaluate import nominal_scenario
    inst = tiny(2, 8)
    p = dataclasses.replace(FASTP, polish=False)
    emp = sample_scenarios(inst, p.n_scenarios, np.random.default_rng(p.seed))
    M = DROMaster(inst, p, "W", empirical=emp)
    nom = nominal_scenario(inst); M.add_bc_scenario(nom.d[0]); M.add_down_scenario(nom.lc[0], nom.lw[0])
    for k in range(5):
        M.add_bc_scenario(inst.lo_d + (inst.hi_d - inst.lo_d) * (k + 1) / 6.0)
    res, sol = M.solve(30)
    M2 = _prune(M, res.x, sol, emp, None, keep_max=2)
    assert len(M2.sc_d) <= 2 and np.allclose(M2.sc_d[0], M.sc_d[0])
    assert M2.solve(30)[0].bound <= res.obj + 1e-6 * abs(res.obj)


def test_prune_drop_keeps_bounds_valid():
    """Dropping binding scenarios may stop C&CG short of the optimum, but LB <= optimum <= UB must still hold."""
    inst = tiny(3, 8)
    ref = solve_dro(inst, "W", dataclasses.replace(FASTP)).objective
    r = solve_dro(inst, "W", dataclasses.replace(FASTP, max_master_mb=1e-6, prune_drop=True, max_iter=30))
    assert r.lower_bound <= ref + 1e-5 * abs(ref) and r.objective >= ref - 1e-5 * abs(ref)


def test_resume_with_size_limit_keeps_bounds_valid(tmp_path):
    inst = tiny(3, 8)
    ref = solve_dro(inst, "W", dataclasses.replace(FASTP)).objective
    ck = str(tmp_path / "ck.pkl")
    solve_dro(inst, "W", dataclasses.replace(FASTP, checkpoint=ck, max_iter=2))
    r = solve_dro(inst, "W", dataclasses.replace(FASTP, checkpoint=ck, max_master_mb=1e-6, prune_drop=True, max_iter=6))
    assert r.lower_bound <= ref + 1e-5 * abs(ref) and r.objective >= ref - 1e-5 * abs(ref)
