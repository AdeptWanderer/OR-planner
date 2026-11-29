# Learnings — how we turn an OR paper into an MVP (living document)

This file is the persistent memory for the "paper → MVP" workflow in this repo. Read it first in any new
session; append to it whenever something non-obvious is learned. The container is ephemeral — commit it.

## A. Reusable workflow (established with MVP #1, repeated for MVP #2)

Each paper becomes a **self-contained package + dashboard + tests + benchmarks**, with the paper's own numbers
used as the yardstick.

| Piece | MVP #1 (`orsched/`) | MVP #2 (`esassp/`) |
|---|---|---|
| Paper | Hashemi Doulabi, Rousseau, Pesant, IJOC 2016 — CP-based B&P&C for OR planning & scheduling | Shehadeh, Tsang, Padman, Kilic, EJOR 329 (2026) 288–307 — OR-to-downstream elective surgery planning under uncertainty (ESASSP, DRO) |
| Location | repo root (`orsched/`, `app.py`, `web/`) | **independent project** `esassp_mvp/` (own README, requirements, tests, docs) |
| Package | `orsched/` (model, generator, master, pricing, cuts, bpc, compact, validate, kpi, dataio) | `esassp/` (model, generator, evaluate, milp, formulations, subproblems, sp, dro, validate, kpi, dataio) |
| Dashboard | `app.py` Streamlit, 6 tabs | `app_esassp.py` Streamlit, 6 tabs |
| Static artifact | `web/index.html` + precomputed `scenarios.json` | `web_esassp/index.html` + precomputed `results.json` |
| Tests | `tests/test_orsched.py` — B&P&C == monolithic CP-SAT optimum | `tests/test_esassp.py` — DRO value == brute-force moment LP |
| Benchmarks | `benchmarks/run_*.py`, `supervise.sh` + `sync.sh` checkpoint to a branch via a separate git worktree | `benchmarks/esassp_*.py`, same supervisor/sync scripts |
| README | quick start, data format, architecture, algorithm *as implemented*, **Differences from the paper**, validation, benchmark table vs. paper, limitations | same sections |

Rules of thumb that paid off:

1. **Read the paper completely before coding**; list the equations you will implement and their numbers.
2. **Derive duals yourself** and then compare to the printed formulas. Printed formulas have typos
   (MVP #1: cover-lifting eq. (39) can produce invalid cuts → use Balas form). Never trust a printed formula that you
   have not checked numerically.
3. **Build an independent oracle first** (simulator / validator / brute force). Every solver result is checked
   against it. In MVP #1 the oracle was a monolithic CP-SAT model; in MVP #2 it is a closed-form evaluator of the
   recourse problems plus an enumeration of worst-case distributions.
4. **Exact cross-check test** at tiny scale (optimum == optimum; bound valid) beats any amount of eyeballing.
5. **Honest reporting**: put a "Differences from the paper" section in the README, and report gaps as measured,
   with the machine/time budget. Open-source solvers (HiGHS, CP-SAT) replace CPLEX/CP Optimizer and are slower.
6. **Time-limit everything**; every long job runs in the background with checkpoints (`supervise.sh`, `sync.sh`)
   and the container may be reclaimed at any time → commit/push at every milestone.
7. The paper's data is usually **not public** → generate synthetic instances with the same recipe and *label them
   as reconstructed*; never present them as the paper's data.
8. Dashboard conventions: sidebar = instance + algorithm switches; main tabs = how it works / data / solver run /
   schedule / KPIs / comparison. The static web artifact is built from precomputed runs (no solver in the browser).

## B. Paper-specific lessons — Shehadeh et al. (EJOR 2026), ESASSP

### Problem
Integrated **assignment + sequencing + scheduling** of elective surgeries over B surgical blocks (OR-days) with
**downstream ICU / ward bed capacity**. First stage: x[i,b,k] (surgery i is k-th in block b, or postponed to dummy
block b'), s[b,k] (scheduled start). Second stage (random): block-capacity recourse Q^BC(x,s,d) (waiting, overtime,
idle) and downstream recourse Q^down(x,l) (ICU / ward excess bed-days). Uncertainty: surgery duration d, ICU LOS l^c,
ward LOS l^w. Models: **SP** (SAA), **DRO-M** (mean-support ambiguity), **DRO-W** (1-Wasserstein ambiguity).

### Key mathematical facts (verified numerically in our tests)
* `Q^BC` is a convex piecewise-linear function of d ⇒ the worst case of `Q^BC − ρ·d` over a box sits on a **vertex**
  (2^m candidates per block of m surgeries). For Wasserstein, each coordinate is in `{lo, d^n, hi}` (3^m).
* DRO-M duality (Prop. 1/2): `sup_P E Q = min_ρ μ·ρ + max_d [Q(d) − ρ·d]`, with ρ multiplying the **scheduled**
  indicator (ρ_i x_ibk), because an unscheduled surgery does not influence Q.
* Dual of Q^BC (my derivation; matches printed (10a)–(10c)): for rows (4c),(4d),(4e) with duals α,β,γ ≥ 0:
  `α_k − α_{k+1} − β_k ≤ c^w`, `Σ_k β_k − γ ≤ c^o`, `γ ≤ c^g`. Hence
  `γ ≤ c^g`, `β_k ≤ c^o + c^g`, `α_k ≤ c^w (m−k+1) + c^o + c^g` — the bounds the paper never prints but needs for
  the τ·dual products.
* Big-M bounds of Prop. 5: `ρ ∈ [−c^g, 2c^o + c^g + c^w K]`, `ζ ∈ [0, c^ward]`, `φ ∈ [−c^ward, c^icu + c^ward]`.
  For Wasserstein the multiplier is bounded by the Lipschitz constant of Q (L1 norm): ν ≤ 2c^o + c^g + c^w K,
  φ_W ≤ c^icu + c^ward — tighter than Prop. 8's ratio.
* LOS characterisation (Prop. 3): monotone binaries r (left ICU by day t), h (left ward by day t);
  ICU occupancy = 1[t ≥ a] − r, ward occupancy = r − h, LOS bounds are sums of these. Max over integer LOS of a
  convex piecewise-linear occupancy cost is a small MILP (our own, simpler linearisation: occupancy product
  `p ≤ e_t, p ≤ y` with `e_t ∈ [0,1]` exact because the optimum is at e ∈ {0,1}).
* Costs: `c_ib = α c^o` (scheduled), `1.5 α c^o` (postponed), `c^g = c^o/1.5`, `c^w = c^o/1.5`,
  `c^icu = c^ward = 1000` per bed-day. An empty block still costs `c^g L_b` (idle), so scheduling a surgery
  *saves* `c^g·d`; volume is capped by overtime and bed excess, not by first-stage costs.
* C&CG needs no feasibility cuts (complete recourse). Terminates finitely (finite vertex set / lattice).
  UB = master objective with δ's replaced by the true sub-problem values; LB = master (dual) bound.
* Symmetry breaking (27)–(29) is only valid for **closed block scheduling** (a block hosts a single class) and
  classes of identical surgeries; (29) forces consecutive positions inside a block.
* Multi-cut (24)/(25): δ^BC = Σ_b δ_b^BC, one cut per block per scenario — tightens the master a lot.

### Conventions / ambiguities I had to settle (documented in the README too)
* Appendices B–J (supplementary) are **not in the PDF**: DRO-W C&CG (Appendix D), data statistics (G), extra
  experiments (H, J), CPU tables (I) are unavailable → DRO-W C&CG is **my own derivation** from (20)–(22).
* Hospital data is private → synthetic reconstruction. Only ENT (μ 74, σ 37 min), OPHTH (μ 38, σ 19 min) and
  VASCULAR (avg LOS 3.5 d) values are quoted in the text; every other type parameter is invented and labelled.
* "(10,7) beds" is read as (weekday, weekend) beds; the text calls them "beds in the ICU and ward during
  (week, weekends)". We expose ICU and ward weekday/weekend separately.
* Stays running past day T: (5b),(5d) sum over [T] while DRO-W uses [T+2]. **Our convention: only days < T are
  costed** (consistent in MILP, oracle and simulator).
* Duration bounds = 20 / 80 % quantiles of the data (as in the paper); we use the mean of the *clipped* in-sample
  distribution as μ so that the ambiguity set contains the sampling distribution.
* Mis-specified distributions (Δ ∈ {0, 0.2, 0.5}): duration gamma(μ, σ²) clipped to `[(1−Δ) lo, (1+Δ) hi]`;
  LOS gamma(mean (1+Δ)μ, σ²) clipped to `[lo, hi]`.
* Printed (4c) uses a big-M for empty positions; M_bk = L_b + (k−1)·d̄_max is valid and tight enough.

### Computational reality
* The paper used CPLEX 12.6 on 16 cores: R-70 takes 1.6–59 min. HiGHS is considerably slower, so interactive
  instances are I ≈ 15–30; bigger ones run as background benchmarks with honest gaps.
* The paper itself says SP solved directly by the solver beats decomposition; DRO-M C&CG is the fastest DRO.

(Sections below are appended as implementation progresses.)

## C. Implementation log / pitfalls
*(filled in while building MVP #2 — see git history)*

### Pitfalls found while building MVP #2 (append-only)
* **HiGHS `setSolution` with a partial hint is dangerous**: it was accepted as an incumbent and returned an objective
  *below* the true optimum (C&CG reported UB < LB). Never warm-start a MILP from a partially specified vector unless
  the result is re-validated. (Symptom to remember: UB < LB or UB below an independent oracle value.)
* **HiGHS thread scheduler is process-global**: setting `threads` to a different value in a later `Highs()` object raises
  an error and the solve silently returns "Not Set". Initialise once (`esassp.milp.set_threads`).
* Bilinear terms `tau_i * dual` linearised with the *dual* bounds derived from the dual feasible set; the resulting MILP
  matched brute-force enumeration to 1e-9 for both mean-support and Wasserstein — good template for "derive, then check
  against enumeration".
* Exact strong-duality test: with (x, s) fixed, C&CG value == moment-LP value over box vertices x integer LOS lattice to
  1e-4 absolute (34850.4195 both) — this also proves Prop. 5 bounds and inequality (26) do not cut off the optimum.
* **Symmetry breaking vs. SAA**: constraints (27)–(29) assume identical surgeries are interchangeable. A Monte-Carlo
  sample gives every surgery its own draw, so the *sampled* SP/DRO-W objective is not symmetric and SB moves the
  in-sample optimum by ~0.5 % (23392 vs 23273 in our test). Exact equality only holds for DRO-M (no sample) or with
  exchangeable scenarios (same draw for a whole class) — that is what the test uses. Treat SB as a modelling
  choice for SP/DRO-W, not as a pure speed-up.
* Test-writing: my own reference LP had a sign error (idle row) — a failing cross-check can be the *reference*; derive
  the oracle independently and re-derive it when it disagrees.

### Workflow decisions for MVP #2 (user instructions)
* Each paper = an **independent project folder** (`esassp_mvp/`), same recipe as MVP #1 but nothing shared in code.
* **Write many tests** (user asked explicitly): 418 tests — hand-computed cases, MILP-vs-enumeration, strong duality against primal LPs,
  parametrised random instances, toggles, experiment JSON, headless Streamlit (`streamlit.testing.v1.AppTest`).
* Long benchmarks: run in the background with a JSONL checkpoint per instance (`benchmarks/run_experiments.py`), 2 workers.
* Details: `esassp_mvp/docs/NOTES.md`.
* **Property tests find generator bugs**: with few ORs and many types, a type could end up with *no block* (its surgeries
  never schedulable). Fixed by letting leftover types share the least-loaded block. Always assert "every entity is
  feasible somewhere" on generated data.

### Supplementary material (lesson, MVP #2)
* **Ask for the supplement early.** The PDF's "Appendix A. Supplementary data" line gives the DOI that hosts it (ScienceDirect `mmc1.pdf`). It held the
  real data tables, the algorithm for the third model, the CPU-time table to benchmark against and sensitivity studies. Deriving the missing algorithm
  independently and verifying it against a primal oracle was still worthwhile: the supplement later confirmed it (Algorithm 2) and the dual (C.4).
* After reading the supplement: re-check *every* "assumption" in the README/notes and upgrade it to "confirmed by Appendix X" or "differs because …".
* **Long runs: look at the first 15 minutes.** The paper-scale DRO runs were started with a master MIP gap of 0.025 %, which made each master solve
  take > 15 min (HiGHS, I = 70). C&CG bounds stay valid with a looser master gap (LB = dual bound), so `Params.master_gap = 0.01` is the right default at
  scale. Also: stream the solver's own log for single-MILP runs (SP), otherwise a 2-hour run is a black box; and a nohup'ed process can disappear silently
  (SP died with no error) — verify `ps` after launching and keep stdout in a file.
* **Background jobs die when the turn ends if started with plain `nohup … &`** (all three paper-scale runs vanished together ~20 min in, twice). Launch
  long jobs with the Bash tool's `run_in_background: true` (timeout up to 7 200 000 ms) so the harness owns them, and verify with `ps` after the turn boundary.
* **A time-limited master MILP can return no incumbent** (HiGHS "Time limit reached", no feasible point). C&CG must catch this: retry with a longer limit,
  and otherwise stop with the best incumbent and the (still valid) dual bound instead of crashing — a 65-minute DRO-W run was lost to an uncaught exception.
  Wrap every solve inside a long loop and keep a regression test (monkeypatched failure) for it.

## Paper-scale DRO-W (R-70) — final outcome (2026-11-29)
* Second attempt (`DRO-W_cap5`, 5 new scenarios/iteration) was killed by the harness at the background time limit (7200 s) while in iteration 11 (LB 297,998, UB 360,086, gap 17.2%, |O| = 51). It wrote **no JSON**, because `run_paper_scale.py` only saves at the end. The log is kept (`paper_scale/R70_10-7_c1_s1_DRO-W_cap5.log`) but no plan was recorded, so nothing from this attempt is on the dashboard/explainer.
* Lesson: solver time limit must be < harness timeout with margin (≥ 5 min), and long runs should checkpoint the incumbent plan every iteration, not only at the end.
* HiGHS masters at |O| ≈ 30–50 hit the 600 s cap every iteration; the master is the bottleneck. DRO-W did not converge at R-70 scale on one HiGHS thread; paper (CPLEX, 16 threads) took 1622 s.

## Making paper-scale C&CG converge (2026-11-29, v2 runs)
* **Diagnose the UB before buying more solve time.** The DRO UB was f(x, multipliers of the master), with multipliers fitted to only ~27 scenarios.
  Re-optimising the multipliers with the plan fixed (`solve_dro(..., fixed=sol)`, an LP C&CG, ~2 min at R-70) gave the true values:
  DRO-W of the old DRO-W plan 354k (reported UB 360k), of the old DRO-M plan 330k, of the SP plan 328k. Most of the reported gap was a loose UB.
  Now `Params.polish` does this for every new incumbent and keeps the scenarios it finds (they are valid for the master too).
* **Full MIP start, never partial.** The polishing LP returns a complete feasible master vector; `Model.solve(start=...)` only passes it
  after `Model.violation(x) <= 1e-6`. This removes the "master_no_incumbent" stops.
* **HiGHS 1.16 bug:** with an accepted MIP start, HiGHS can return the start unchanged but report an objective (and dual bound) lower than
  c·x (seen: off by exactly 500 on a tiny DRO-W master). Guard: if |obj − c·x| > 1e-6·|obj|, re-solve without the start. Always trust c·x.
* **DRO-W cuts per sample.** Adding a new scenario's cuts for all N samples gave ~2 500 rows per scenario at R-70; `w_cuts="own"` adds them only
  for the sample whose separation produced it (missing (r, n) cuts get added later if violated). Same optimum (tests), much smaller master.
* **Checkpoint every iteration** (`Params.checkpoint`, pickle of scenarios + cut sets + LB/UB/incumbent/history/elapsed) and give each call a
  budget below the harness' 2 h background limit; calling again resumes and `Result.time` is cumulative.

## Paper-scale reproduction: what we learned (ESASSP R-70, 2026-11-29)
* **Check what the seed changes before proposing "more seeds".** In our generator the DRO-M instance is seed-independent (only SAA samples change), so a second
  seed cannot test the paper's "5 random instances". Know your instance generator before using it as an explanation.
* **Rule out causes one at a time and write them down** (NOTES §12 audit table): master tolerance (1e-4 run), solver (CPLEX on NEOS tracks HiGHS within ~1.5 %),
  multiplier bounds (same as the supplement). What remains is stated as "not reproduced", not hidden.
* **Volumes are a weak comparison** when the objective is flat: two DRO-M plans with 55 and 59 surgeries differ by 0.1 % in value. Compare costs and PE first.
* **NEOS from a cloud container**: XML-RPC (port 3333) is unreachable through the proxy; the web form on 443 works (needs a non-default User-Agent, an e-mail the
  user provides — read from a user-uploaded file, never written by us —, ≤ 16 MB plain-text uploads; CPLEX gets 4 threads). Strip the job password from saved logs.
* **mawk buffers its input**: an `awk` filter in a Monitor pipeline stays silent on low-volume logs; use `grep --line-buffered` (or `awk -W interactive`).
* **Background jobs cap at 2 h** in this harness: every long run needs a checkpoint and a per-call budget below 2 h; a resumed run has no master point yet
  (anything that needs one, e.g. cut pruning, must handle that case).

## Exploit instance structure before buying solver time (ESASSP exact DRO-M, 2026-11-29)
* **Check the instance for exchangeability.** In R-70, every surgery of a type has identical data, and every block holds one type.
  Under a mean-support ambiguity set, the worst-case BC cost then depends only on the block's count n. A 2^n-vertex LP per (type, n) gives an
  exact table, so the hard BC part of the master disappears. Gate: the table must equal `wc_bc_mean` at the table's start times and never
  exceed it elsewhere.
* **A sup of convex functions is convex**: for fixed P, E_P[Q^down(y, l)] is convex in the patient-day incidence y. So any feasible worst-case
  distribution gives a globally valid Benders cut, and the cut is tight where P is worst case.
* **Take the primal of the LP you actually solved.** The first cuts used distributions with exact means over the *finite* Kelley pool.
  They were valid but far from tight: 20–30 % below the plan value, and Benders stalled at 1 %. Kelley's LP has bounded multipliers (Prop. 5),
  so its exact primal prices mean deviations (c_icu + c_ward up / c_ward down for ICU; c_ward up / 0 down for ward). That primal equals the
  Kelley value on the same pool, which makes the cuts tight. After the fix, Case-10 closed to the C&CG optimum in about 2 min (C&CG: 812 s).
  The bounds do **not** change the model: widening the box ×10 leaves the worst case unchanged to the cent (4 Case-10 plans). The bounds are
  the per-day sensitivities of Q^down, so on the full support the priced and exact-mean worst cases coincide. Only a finite pool separates them.
* **Unscheduled patients need a marginal too**, or the cut is invalid for plans that schedule them. A two-point marginal with the exact mean,
  comonotone across patients, keeps the distribution finite and exact.
