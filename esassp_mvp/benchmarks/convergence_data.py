"""Collect LB / UB vs time of every R-70 paper-scale run into web/convergence.json (for the convergence page).

Sources: C&CG logs (one line per iteration, wall-clock stamps), v2 checkpoints (cumulative t_total per iteration,
correct across resumes) and the HiGHS log of the SP extensive form (BestBound / BestSol / time).
usage: python benchmarks/convergence_data.py"""
import json, pickle, re, sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
ps = root / "benchmarks" / "paper_scale"
PAPER_CPU = {"SP": 2932, "DRO-M": 610, "DRO-W": 1622}     # Table I.1, R-70, (10,7), Cost 1 (mean of 5 instances, CPLEX 16 cores)
PAPER_ITERS = {"DRO-M": 10}                                 # Appendix G.4


def hms(s):
    h, m, x = map(int, s.split(":"))
    return 3600 * h + 60 * m + x


def from_log(path):
    pts, t0 = [], None
    for line in open(path):
        m = re.match(r"(\d\d:\d\d:\d\d) start", line)
        if m and t0 is None:
            t0 = hms(m.group(1)); continue
        m = re.match(r"(\d\d:\d\d:\d\d) \[[MW]\] it\s+(\d+)\s+LB\s+(-?[\d.]+)\s+UB\s+(-?[\d.]+)", line)
        if m and t0 is not None:
            t = hms(m.group(1)) - t0
            if t < 0: t += 86400
            pts.append(dict(t=t, it=int(m.group(2)), lb=float(m.group(3)), ub=float(m.group(4))))
    return pts


def from_ck(path):
    st = pickle.load(open(path, "rb"))
    return [dict(t=h["t_total"], it=h["iter"], lb=h["lb"], ub=h["ub"]) for h in st["hist"]]


def from_highs(path):
    pts = []
    row = re.compile(r"^\s*[A-Z]?\s+\d+\s+\d+\s+\d+\s+[\d.]+%\s+(-?inf|[\d.]+)\s+(inf|[\d.]+)\s+.*?([\d.]+)s\s*$")
    for line in open(path):
        m = row.match(line)
        if m and m.group(1) != "-inf" and m.group(2) != "inf":
            pts.append(dict(t=float(m.group(3)), lb=float(m.group(1)), ub=float(m.group(2))))
    return pts


def main():
    runs = []
    def add(name, model, version, pts, note):
        if pts:
            last = pts[-1]
            runs.append(dict(name=name, model=model, version=version, points=pts, note=note,
                             final=dict(t=last["t"], lb=last["lb"], ub=last["ub"],
                                        gap=(last["ub"] - last["lb"]) / abs(last["ub"]))))
    add("SP (HiGHS, one MIP)", "SP", "v1", from_highs(ps / "nohup_SP.out"), "single MILP; time limit 6900 s")
    add("DRO-M v1", "DRO-M", "v1", from_log(ps / "R70_10-7_c1_s1_DRO-M.log"), "plain C&CG; stopped at time limit")
    add("DRO-W v1", "DRO-W", "v1", from_log(ps / "R70_10-7_c1_s1_DRO-W.log"), "plain C&CG; master found no incumbent, stopped")
    add("DRO-W v1 (cap 5)", "DRO-W", "v1", from_log(ps / "R70_10-7_c1_s1_DRO-W_cap5.log"), "killed at the 2 h harness limit, no plan saved")
    for model in ("DRO-M", "DRO-W"):
        ck = ps / f"R70_10-7_c1_s1_{model}_v2.ck.pkl"
        if ck.exists():
            add(f"{model} v2", model, "v2", from_ck(ck), "accelerated C&CG (exact UB, MIP start, checkpoints); in progress")
    out = dict(instance="R-70, (10,7) beds, Cost 1, N = 50", paper_cpu=PAPER_CPU, paper_iters=PAPER_ITERS, runs=runs)
    (root / "web" / "convergence.json").write_text(json.dumps(out))
    for r in runs:
        f = r["final"]
        print(f"{r['name']:22s} pts {len(r['points']):4d}  t {f['t']:7.0f}s  LB {f['lb']:10.0f}  UB {f['ub']:10.0f}  gap {100 * f['gap']:6.2f}%")


if __name__ == "__main__":
    main()
