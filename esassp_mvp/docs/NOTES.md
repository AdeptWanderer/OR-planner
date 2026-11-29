# ESASSP — technical notes (derivations, conventions, pitfalls)

Companion of the README; the cross-project workflow lives in `../docs/LEARNINGS.md`.

## 1. Notation (0-based in code)
I surgeries, B blocks (OR-days) with length L_b and K_b positions, T days. x[i,b,k] ∈ {0,1}, x[i,b'] postponed, s[b,k] ∈ [0, L_b].
d_i ∈ [lo_i, hi_i] minutes; l^c_i ∈ [lc_lo, lc_hi], l^w_i ∈ [lw_lo, lw_hi] days (integers).

## 2. Second-stage problems in closed form (oracle)
Q^BC for a block with ordered surgeries 1..m (waiting w, overtime o, idle g):
`w_1 = 0, w_k = max(0, w_{k-1} + s_{k-1} + d_{k-1} − s_k)`, `o = max(0, w_m + s_m + d_m − L)`, `g = L − Σd + o` (≥ 0).
Empty block: `g = L`. Q = c^w Σw + c^o o + c^g g. Verified against the LP (4b)–(4e).
Q^down: ICU days a..a+l^c−1, ward days a+l^c .. a+l^c+l^w−1 (a = surgery day); u_t = (ICU_t − Bed_t)^+, only t < T costed.

## 3. Dual of Q^BC and the bounds the paper does not print
Rows: (4c) w_k − w_{k−1} ≥ s_{k−1} − s_k + d_{k−1}[α_k]; (4d) o − w_k ≥ s_k + d_k − L [β_k]; (4e) g − o ≥ L − Σd [γ].
Dual feasibility: `α_k − α_{k+1} − β_k ≤ c^w`, `Σ_k β_k − γ ≤ c^o`, `γ ≤ c^g`, all ≥ 0 (α_{m+1}=0; w_1 is fixed so no row).
Hence `γ ≤ c^g`, `β_k ≤ c^o + c^g`, `α_k ≤ c^w (m−k) + c^o + c^g`.
The coefficient of d_i in the dual objective is `E_i = α_{k+1} + β_k − γ ∈ [−c^g, ᾱ_{k+1}+β̄_k]` (k = position of i) — the bilinear
term τ_i E_i is linearised with these bounds. Verified: MILP == enumeration (mean-support and Wasserstein).

## 4. DRO-M (mean-support)
`sup_P E Q = min_ρ μ·ρ x + max_d [Q(d) − ρ·d x]`. Prop. 5 bounds: ρ ∈ [−c^g, 2c^o + c^g + c^w K], ζ ∈ [0, c^ward], φ ∈ [−c^ward, c^icu + c^ward].
The multiplier is attached to the *scheduled* indicator because an unscheduled surgery does not influence Q.
Test: with (x,s) fixed, C&CG == moment LP over the 2^m box vertices × integer LOS lattice (1e-6).

## 5. DRO-W (derived; Appendix D missing from the PDF)
`sup_{W1(P,P_N) ≤ ε} E Q = min_{ν ≥ 0} εν + (1/N) Σ_n max_d [Q(d) − ν‖d − d^n‖_1]`; per coordinate the objective is convex-kink + concave-kink,
so the maximiser is in `{lo_i, d^n_i, hi_i}`. ν ≤ Lipschitz constant of Q (L1) = ρ̄; φ_W ≤ c^icu + c^ward.
Master: one recourse copy per scenario r, cuts for every n: `δ_{n,b} ≥ Q_b(d^r) − ν Σ_{i∈b} |d^r_i − d^n_i|`, `δ^down_n ≥ Q^down(l^r) − φ_W Σ_i (|Δl^c| + |Δl^w|)`.
Test: fixed (x,s): C&CG == transport LP over {lo, d^n, hi}^m candidates; ε = 0 gives the SAA value; value is non-decreasing in ε.

## 6. LOS characterisation used in the separation MILP (Prop. 3 variant)
R_t = 1 if the patient has left the ICU by day t (monotone), H_t = 1 if left the ward (monotone, H ≤ R).
ICU occupancy `1[t ≥ a] − R_t`, ward occupancy `R_t − H_t`, `l^c = l^c_lo + Σ_{free t}(1 − R_t)`, `l^w = Σ_t (R_t − H_t)`.
Variables are fixed outside the windows `[a+lcLo, a+lcHi)` and `[a+lcLo+lwLo, a+lcHi+lwHi)`. Excess product: `p ≤ e_t`, `p ≤ occupancy`, `e_t ∈ [0,1]`
(exact: for binary occupancy the optimum has e_t ∈ {0,1}). Timeline extended to `T_ext` so stays never get truncated; only days < T cost.

## 7. Conventions and ambiguities
See README "Differences from the paper". Additional: weekend beds apply to days ≥ 5; surgeries run Mon–Fri (5 blocks days).
Blocks are closed (one type per block); K_b = min(max_positions, I_c, ⌊L / lo_d⌋).

## 8. Pitfalls found (chronological)
1. HiGHS `setSolution` with a partial vector acted as an *invalid incumbent* (UB < LB, UB below the oracle). Removed; never warm-start without re-validation.
2. HiGHS thread scheduler is process-global; per-solve `threads` changes error out ("Not Set" model status).
3. SB (27)–(29) is not exact for SAA (each surgery has its own draw): the sampled optimum moved 0.5 %. Test uses exchangeable scenarios.
4. A failing cross-check can be the *reference* (sign error in my own test LP).
5. Test tolerances: MILP feasibility tolerance gives ~3e-6 absolute differences on values ~8 000 — compare with 1e-3 absolute.
6. Streamlit ≥ 1.50: `use_container_width` is deprecated → `width="stretch"`.
7. Parallel benchmark workers share cores: two runs × 2 threads each are ~2× slower than a solo 4-thread run; gaps in the table are for this setting.

## 9. Computational observations (HiGHS)
SP extensive form (N=50, I=40) solves in < 1 min. DRO-M C&CG: I=24 converged in ≈ 4 min (49 iterations, master 5–9 s each); DRO-W needs ~3× more
recourse copies (many (n,r) cuts) and stalls around 1 % gap in 5 min. Master solve time, not separation, dominates (separation < 0.3 s).

## 10. What the paper's online supplement (mmc1.pdf, 44 pp.) confirmed or changed
Read after the first version was built; the DOI of the article carries the supplement (page 305 of the PDF).
* **Algorithm 2 (Appendix D) = the DRO-W algorithm derived here**: master (D.3) with scalar ν, φ and ψ = ν·x, φ·x; per-sample
  (n) sub-problems (C.26) / (C.37); UB = master − mean(δ) + mean(sub-problem values); scenarios added for *every* n. Differences in detail: the paper starts with
  an empty scenario set (we start from the nominal scenario), adds all N scenarios per iteration (we add the most violated N/3, de-duplicated), and uses
  crude bounds for ν̄, φ̄ (D.4); ours are the Lipschitz constants 2c^o + c^g + c^w K and c^icu + c^ward (tighter, tested not to cut optima).
* **Dual of Q^BC (C.4) is identical to the one derived here** (including the printed `∀k ∈ [K_b]` typo-free form) and Prop. 11's three-way choice
  `d_i ∈ {lo, d^n, hi}` with the penalty weighted by x (C.28) matches the enumeration used in `subproblems.py`.
* **Horizon convention (Remark 3)**: ICU/ward needs beyond T are *not* part of the objective — same as the convention chosen here.
* **"(10,7) beds" = (beds on weekdays, beds on weekend)** (Appendix J.1: "(20,20), (15,15), …, (5,5)"), for ICU and ward alike. Confirmed.
* **Real data** (Appendix G): Table G.1 (5 cardiac types), G.5 (Min & Yih, 9 specialties + shares), G.7 (R-I, 10 types) and the block schedules
  G.2 / G.4 / G.6 are now in `generator.py` (`paper_instance("Case"|"R"|"M", I)`). The 16,613-case hospital data itself stays private; the tables give
  mean/sd only, so durations/LOS are still **gamma-distributed with those moments, clipped at the 20/80 % quantiles** (the paper uses empirical quantiles).
  Case-I: I/5 surgeries per type, one OR per type Mon–Fri. R-I: I/10 per type. M-I: type shares of G.5.
* **Cost structures 3 and 4** appear in Tables G.1/I.1 but are defined in the main text only partially; we implement Costs 1 and 2.
* **Paper CPU times (Table I.1, CPLEX 12.6, 16 cores)**: R-70, (10,7) beds, Cost 1: SP 2932 s, DRO-M 610 s, DRO-W 1622 s; (5,2): 1218 / 264 / 1100 s.
  R-100: 1999 / 1526 / 1750 s. Symmetry breaking cut R-70 times from 1120 → 610 s (Cost 1); valid inequalities cut DRO-M from 21 → 10 iterations.
* **Appendix F**: Benders decomposition of the SP is *worse* than the direct MILP (gaps 11–23 % after 2 h) — consistent with solving SP as one MILP here.
* **Sensitivity (App. J, R-130)**: SP schedules more surgeries than DRO-M, the gap widening as beds shrink (e.g. (5,5): 83 vs 68); raising c^icu = c^ward from
  100 to 1200 cuts DRO-M volume 127 → 60. Qualitatively reproducible with `paper_instance` and the app sliders.

## 11. Paper's stopping rule and timing setup (from the PDFs, read 2026-11-29)
* Algorithm 1 step 4.4: stop when (UB − LB)/UB ≤ ε, "where ε could be set to zero" — no numeric tolerance is given; treat as solved to optimality.
* Table I.1 times are **means over five random instances** per (I, cost, beds) (§6.8); CPLEX 12.6.2, AMPL, 2 × 8-core Xeon 4208, 128 GB.
* Appendix G.4: DRO-M on R-70, Cost 1, (10,7): **10 iterations, 610 s** with the VIs (21 iterations, 4 435 s without); R-100 w/o VIs stops at iteration 5 with 47 % gap.
* Table G.1: without SB constraints DRO R-70 times rise (Cost 1: 610 → 1 120 s); SP does not solve R-100 in 2 h without SB.
* §6.1: N = 50 chosen by MCO (approximation gaps 1–5 %); (ε_d, ε_l) = (50, 5) by cross-validation.

## 12. Paper → code audit (checked against the main text and mmc1.pdf on 2026-11-29)
Status: **=** same as the paper · **≈** equivalent form · **≠** deliberate difference · **?** not verified.

| Paper element | Code | Check (test) | Status |
|---|---|---|---|
| First stage X, eq. (2): assignment/postponement, position ordering, s ≤ L·occupied | `formulations.FirstStage._constraints` | `test_formulations.py`, `validate.py` | = |
| BC recourse (4a)–(4e) | `formulations.add_bc_recourse`; closed form `evaluate.block_costs` | `test_core::test_closed_form_bc_equals_lp_of_constraints_4b_4e` | = |
| Downstream recourse (5a)–(5e) (y, z eliminated) | `formulations.add_down_recourse`; `evaluate.down_cost` | `test_formulations.py`, `test_evaluate.py` | ≈ |
| Only days t < T costed (Remark 3) | `evaluate.occupancy`, `down_cost` | `test_evaluate.py` | = |
| SP = SAA extensive MILP, N = 50 | `sp.solve_sp` | `test_core::test_sp_milp_objective_equals_oracle` | = |
| Ambiguity sets (7) mean-support | `dro.DROMaster(kind="M")` | `test_dro_properties::test_dro_m_fixed_solution_equals_moment_lp` | = |
| Prop. 1 / (10): BC worst case, τ binary → box vertices | `subproblems.bc_sub` (enumeration ≤ 11, else dual MILP) | `test_core::test_bc_sub_milp_equals_enumeration` | ≈ |
| Prop. 2 / (12)–(16): LOS worst case on monotone binaries (v, r, h) | `subproblems.down_sub` (R, H) | `test_core::test_down_sub_milp_equals_lattice_enumeration` | ≈ |
| Wasserstein sets, Props. 4–6, (20)–(22), Algorithm 2 (mmc1) | `dro.DROMaster(kind="W")` | `test_core::test_dro_w_dual_value_equals_primal_transport_lp` | = (Alg. 2 confirmed) |
| Prop. 8 bounds on ν, φ_W | `rho_hi`, `phiw_hi` (tighter: Lipschitz bound) | transport-LP tests | ≠ (tighter, valid) |
| McCormick links (18c)–(18e) | `dro._mccormick` | strong-duality tests | = |
| Algorithm 1 steps 1–5 (one d and one l scenario per iteration, UB of step 4.4) | `dro.solve_dro` with `polish=False` | `test_core::test_bounds_valid_every_iteration` | = |
| Initial O = ∅ | we start with the nominal (mean) scenario | — | ≠ (harmless: any O gives a relaxation) |
| Multi-cut (24)/(25) | `Params.multicut` | `test_core::test_toggles_do_not_change_dro_m_optimum` | = |
| VI (26) / Prop. 7 bound on ρ | `Params.rho_bound` | same | = |
| Symmetry breaking (27)–(29) | `FirstStage._symmetry` | `test_core::test_symmetry_breaking_keeps_optimum_when_scenarios_are_exchangeable` | = |
| Termination (UB − LB)/UB ≤ ε, "ε could be zero" | `Params.gap` = 1e-3 | — | ≠ (we stop at 0.1 %) |
| Master solved to optimality each iteration (CPLEX) | `Params.master_gap` (0.01 in v1/v2; 1e-4 in the "paper" run) | — | ≠ in v1/v2; ≈ in "paper" run |
| R-I data: Mannino et al. (Tables G.6/G.7), 50 blocks; type counts by data share | `generator.PAPER_R`, `paper_instance("R", …)` | `test_paper_data.py` | = (main text §6.1 says R = Min & Yih; supplement headings say Mannino; we follow the supplement) |
| Supports = 20 %/80 % quantiles | `generator._summary` | `test_paper_data.py` | = |
| Cost 1 / Cost 2 (§6.1), c_ib by eq. (30), α = 0.5 | `generator.paper_instance(cost=…)` | `test_paper_data.py` | = |
| Cost 3 / Cost 4 (appendix tables only) | — | — | ≠ not implemented (definitions not in our text) |
| (10,7) and (5,2) beds, T = 7, L = 8 h | `paper_instance(beds=…)` | `test_paper_data.py` | = |
| (ε_d, ε_l) = (50, 5) | benchmark params | — | = |
| Out-of-sample: N′ = 10 000, Δ ∈ {0, 0.2, 0.5}, PE / ME (§6.4–6.6) | `evaluate.sample_scenarios`, `kpi.py`, `eval_paper_scale.py` | `test_evaluate.py` | = |
| Times: mean of 5 random instances per setting, CPLEX 12.6.2, 16 cores | one instance (seed 1), HiGHS 1.16, 1 thread | — | ≠ |
| Paper DRO-M R-70 Cost 1: 10 iterations, 610 s (App. G.4) | ours: ≥ 27 iterations, not converged in 2 h (v1, master gap 1 %); paper-faithful run (master gap 1e-4): **23.1 % gap after 10 iterations** (LB 321 182, UB 417 740) | `benchmarks/paper_scale/R70_10-7_c1_s1_DRO-M_paper.log` | ? open — ruled out: master tolerance (1e-4 run), solver (CPLEX 20.1 on NEOS, 4 threads: 22.96 % gap after 10 iterations vs HiGHS 23.11 %; the two runs track each other within ~1.5 % at every iteration), multiplier bounds (identical to Prop. 5 / App. C.5). Remaining suspect: the instance draws (paper averages 5 random R-70 instances; generation details beyond Table G.7 not given) |

## 13. CPLEX (NEOS) vs HiGHS on R-70 (2026-11-29)
* NEOS gives CPLEX 20.1.0 **4 threads** (a request for 16 is capped). Uploads ≤ 16 MB, plain text only (gzip refused); our compact MPS writer halves HiGHS' file size.
* SP, 2 h: CPLEX 4 threads → 65 surgeries, UB 318 601, LB 316 396, gap 0.69 %; HiGHS 1 thread → 65 surgeries, UB 317 801, LB 316 407, gap 0.44 %.
  The paper's 2 932 s (CPLEX 12.6, 16 cores, mean of 5 instances) is not reproduced by CPLEX on 4 threads either.
* DRO-M, Algorithm 1 as published, master gap 1e-4: CPLEX master solve times 8, 13, 85, 133 s at iterations 1–4 (HiGHS 8.5, 22, 70, 257 s); bounds per iteration
  within ~1.5 % of the HiGHS run; 22.96 % gap after 10 iterations (paper: converged in 10). The solver is not the cause.
* DRO-W masters (≥ 28k rows) take CPLEX on NEOS longer than HiGHS's 600 s cap without raising LB past the carried 319 094.

## 14. Due-diligence audit (2026-11-29): model, data, algorithm and reported numbers re-checked against both PDFs
**Checked and consistent** (no error found):
* First stage (2), BC recourse (4a)–(4e) incl. big-M and (4d) for every position, downstream (5a)–(5e) incl. stays beyond T not charged; SP (6).
* Ambiguity sets (7), Props. 1–2 duals, Algorithm 1 steps 1–5 incl. the step-4.4 UB, multi-cut (24)/(25), VI (26) = Prop. 7
  (our 0-based `K_b − k` equals the paper's `K_b − k + 1`), multiplier bounds of Prop. 5 / App. C.5, symmetry breaking (27)–(29).
* R-I data: 10 types × I/10 surgeries each (App. G.3; = 7 per type for R-70), Table G.6 blocks (one room per type, Mon–Fri, 50 blocks),
  Table G.7 means/SDs, Cost 1/2 (§6.1), c_ib = α c^o with α = 0.5 and ×1.5 for postponement (eq. 30), (10,7)/(5,2) beds, T = 7, L = 480.
* Out-of-sample protocol (§6.4–6.5): gamma, durations clipped at [(1−Δ)lo, (1+Δ)hi], LOS mean (1+Δ)μ clipped at [lo, hi]; RelTC = (SP − DRO)/DRO.

**Not specified in the paper, so our choice is a convention** (each could change the instance, none can be checked without the authors' files):
* supports = 20/80 % quantiles "of actual data": we use gamma quantiles rounded to integers for LOS (e.g. VASCULAR ICU [1, 6], ENT/OPHTH [0, 0]);
* DRO-M means μ: the mean of the clipped distribution (the table mean is outside some supports, e.g. ENT μ_c = 0.1 with support {0});
* the SAA sample distribution (the paper's "IS" and "Δ = 0" columns of Table 5 differ, so its in-sample samples are not plain gamma);
* K_b (we cap at 6 positions; not binding at R-70).

**Reported numbers we can compare** (R-70, (10,7), Cost 1):
* SP volume 65 = paper 65. Mean PE over the week, Δ = 0: ICU SP 0.27 (paper 0.19), DRO-M 0.01–0.07 (paper 0.03); ward SP 0.21 (paper 0.16), DRO-M 0.03–0.09
  (paper 0.08). Same order and direction.
* Idle after the last surgery (used blocks): SP 3.9 h (paper 3.4 h) — close; DRO-M 3.3–3.4 h (paper 4.7 h) and DRO-M mean overtime 40–105 min
  (paper: "approximately zero overtime"). Our DRO-M plans pack 3–6 surgeries into early-week blocks. Diagnostic `benchmarks/spread_plans.py`:
  re-spreading the same surgeries evenly makes the exact DRO-M value **worse** (55: 358 032 → 365 706; 59: 357 612 → 365 934; DRO-W too), so the
  packing is optimal-ish behaviour on *our* instance (bed pressure), not a solver artefact → our instance has more bed pressure than the paper's.
* Table 5 (RelTC 0.64 SP vs DRO-M) cannot be a fraction of total cost: ~97 % of TC is idle time (SP: 309k of 318k), so all plans are within a
  few % of each other. Either RelTC is in %, or the paper's TC excludes idle. Without idle our RelTC is 0.98–1.24 (same order as 0.64); with
  idle, SP is 1.7–4.9 % cheaper than DRO-M at Δ = 0 (the paper reports DRO cheaper).

**Methodology notes on our side**
* Relative gaps are inflated by the near-constant idle term (all-empty idle = c^g · 50 · 480 = 416k): SP's "0.44 %" is ~1.4k, a large share of the
  ~8k controllable cost; the DRO-M 8.2 % gap (29k) exceeds it several times. The weak side is the DRO lower bound.
* Iteration-count gap (paper DRO-M: 10 iterations) remains unexplained after ruling out master tolerance, solver and multiplier bounds; given the
  bed-pressure evidence above, an instance-convention difference (supports/means) is the most likely cause.

**SP volume on two more paper settings** (R-70, SP, HiGHS 1 thread, 6 900 s, `benchmarks/paper_scale/R70_5-2_c1_s1_SP.json`, `R70_10-7_c2_s1_SP.json`):

| Setting | Ours (gap) | Paper Table 1 |
|---|---|---|
| Cost 1, (10,7) | 65 (0.44 %) | 65 |
| Cost 1, (5,2) | **49** (0.22 %) | 50 |
| Cost 2, (10,7) | **70** (0.15 %, nothing postponed) | 62 |

* (5,2) matches (±1, within the gap). This is a second independent check that the bed-capacity side of our instance is right.
* Cost 2 does **not** match: we get 70, the paper 62. Cost 2 changes only c^o: 26 → 100 $/min. c^g = c^w = c^o/1.5 and c_{i,b} = α c^o (eq. 30)
  all scale with it; only the $1 000 bed-day cost is fixed. Write the objective as λ·A(x) + B(x), where B is the bed cost. As λ grows, the optimum's
  A cannot rise and its B cannot fall. Volume, however, has no guaranteed direction, so the paper's 65 → 62 is *not* provably wrong.
* Our own solves pass that revealed-preference test (`benchmarks/cost2_check.py` → `paper_scale/cost2_check.json`, same 50 SAA scenarios):

  | Plan | A (c^o part) | B (beds) | E[overtime] | Cost 1 value | Cost 2 value |
  |---|---|---|---|---|---|
  | Cost 1 plan, 65 surgeries | 310 921 | 6 880 | 2 min/week | **317 801** | 1 202 731 |
  | Cost 2 plan, 70 surgeries | 304 557 | 15 240 | 2 min/week | 319 797 | **1 186 612** |

  Each plan is best under its own costs. The Cost 2 objective re-evaluates to within 20 of the solver's. So our 70 is a correct optimum
  for our instance.
* On our instance, expected overtime is about 2 minutes per week. A higher c^o therefore only makes idle time dearer, which pushes us to
  schedule more. For the paper to drop surgeries at $100/min, overtime must be a real risk in its instance. That suggests heavier or more variable
  durations than ours. **Unexplained; the most likely cause is the duration convention** (support and SAA distribution, both unspecified).
  This sits uneasily with our earlier "more bed pressure" finding: both point to the instance, not to the model or solver.
* Side observation: without downstream the objective is exactly proportional to c^o, so plans should not change with cost. The paper's
  R "w/o down" rows (70/70) are consistent with that. Its M and Case rows are not: Case SP 40 → 36, Case DRO-M 29 → 25, M DRO-M 68 → 67.
  This is most likely ties or time/gap limits.

## 15. Exact DRO-M on R-70: gap 8.19 % → 3.42 % (2026-11-29)
**Why it is exact.** The R instances have identical surgeries within each type and one single-type block per (type, day). The DRO-M set
constrains only per-surgery means and supports. Hence:
* **BC part.** The worst case separates by block. Its minimum over start times depends only on the block's count n: an exact table from a
  2^n-vertex LP (`block_table`). Gate: table = `wc_bc_mean` at the table's starts, and never above it at other starts (tests).
* **Downstream part.** For any LOS distribution P, f_P(y) = E_P[Q^down(y, l)] + Σ_i σ_i(y)·pen_i(P) is convex in y and ≤ the bounded worst
  case. pen_i prices P's mean deviations exactly as the multiplier bounds of Prop. 5 do: ICU +(c_icu + c_ward) / −c_ward per day; ward
  +c_ward / 0. Linearising f_P at the plan that generated P gives a globally valid cut, tight there.
* **Unscheduled patients.** They get an exact-mean two-point marginal, coupled comonotonically.
* **First attempt and its fix.** The first version required exact means *over the finite Kelley pool*. Its cuts were 20–30 % below the plan
  value and Benders stalled at 1 % on Case-10. With priced deviations (the exact primal of Kelley's bounded LP), the primal equals the Kelley
  value and Case-10 closes to the C&CG optimum.
* **The Prop. 5 bounds do not change the DRO-M value.** Widening the multiplier box ×10 (ζ also allowed negative) leaves the downstream worst
  case of 4 random Case-10 plans unchanged to the cent. The bounds equal the per-day sensitivities of Q^down, so pricing a mean deviation is
  never cheaper than restoring the mean on the full support.

**Bug found on the way.** `down_sub` returned the MIP incumbent. If its 30 s limit stopped the MIP early, the Kelley "UB" could be too
low. It now returns the dual bound, which over-estimates the max and so keeps every UB valid. The 53-surgery plan was re-verified on the new
code with tolerance 1e-6: 349 216.06, the same value.

**R-70 run** (`R70_10-7_c1_s1_DRO-M_exact.json`, seeded with 845 LOS scenarios from the C&CG checkpoints, 150 s Kelley per plan, master gap
1e-4 on 3 threads):

| Iteration | 1 | 2 | 3 | 4 | 6 | 8 | 10 | 12 | 14 |
|---|---|---|---|---|---|---|---|---|---|
| LB | 313 590 | 326 029 | 330 059 | 333 241 | 334 305 | 336 037 | 336 807 | 336 987 | **337 287** |

**UB.** A local search screens moves with a valid cheap UB: the incumbent's per-type multipliers plus one `down_sub`. Each new incumbent
gets a full Kelley evaluation. The path went 357 608 (59) → 356 721 (59) → 354 357 (57) → 352 827 (56) → 351 037 (55) → 349 744 (54) →
**349 216 (53)**. The 53-plan schedules no CARD and no GYN, and 4 of 7 VASCULAR patients.

* **Independent certificate of the UB.** The older fixed-plan C&CG (`solve_dro(..., fixed=plan53)`, polish off, no Kelley) converges in
  844 iterations / 26 min to LB = UB = 349 216.0568 (`R70_10-7_c1_s1_DRO-M_best53_ccg_fixed.json`). A 200-iteration run had bracketed it at
  344 183 ≤ 349 216 ≤ 355 757.
* **Gap:** (349 216.06 − 337 286.54) / 349 216.06 = **3.42 %**, proven: both bounds come from valid, independently checked computations.
* **Volumes:** the paper's DRO-M plan has 54 surgeries; our best plan now has 53 (it had 59).
* **Out of sample, Δ = 0:** short of ICU beds on 0.4 % of days, ward 2.3 % (paper 3 % / 8 %); mean total cost 330 531 (SP plan 317 721).

**What limits it now.** The LB gains about 30 per iteration at 11 min each, because each cut is linear and the downstream worst case is very
curved in the counts. Exact embedding of the top-80 worst-case scenarios is valid (Case-10) but makes the R-70 master too slow: no
iteration finished in 28 min. A stronger relaxation of the downstream worst case is the remaining lever.
