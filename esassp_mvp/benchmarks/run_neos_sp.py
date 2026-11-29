"""SP on R-70 (paper data, N = 50, (10,7), Cost 1) with CPLEX on NEOS -- the solver of the paper.
usage: NEOS_EMAIL=... python benchmarks/run_neos_sp.py <seconds> [threads]   -> paper_scale/R70_10-7_c1_s1_SP_neos.json"""
import json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from esassp import Params, paper_instance
from esassp.sp import build_sp
from esassp.neos import solve_model
from esassp.experiment import instance_record, solution_record
from esassp.result import Result

secs = float(sys.argv[1]); thr = int(sys.argv[2]) if len(sys.argv) > 2 else 16
out = Path(__file__).resolve().parent / "paper_scale"
tag = "R70_10-7_c1_s1_SP_neos"
logf = open(out / f"{tag}.log", "a")
def log(s):
    logf.write(f"{time.strftime('%H:%M:%S')} {s}\n"); logf.flush()
inst = paper_instance("R", 70, beds="(10,7)", cost=1, seed=1)
p = Params(n_scenarios=50, time_limit=secs, gap=1e-4, threads=thr, seed=1)
m, fs, N = build_sp(inst, p)
log(f"start {tag}: cols {m.n_vars} rows {m.n_rows} limit {secs}s threads {thr}")
t = time.time()
res = solve_model(m, secs, 1e-4, threads=thr, log=log, workdir=str(out))
nm = res.neos
(out / f"{tag}.cplex.log").write_text(nm["log"])
log(f"done: status {res.status} obj {res.obj:.2f} bound {res.bound:.2f} cplex {nm['cplex_seconds']}s threads {nm['threads']} wall {nm['wall']:.0f}s")
if res.x is not None:
    sol = fs.extract(res.x)
    r = Result("SP", sol, res.obj, res.bound, max(0.0, (res.obj - res.bound) / abs(res.obj)), nm["cplex_seconds"], res.status)
    rec = dict(tag=tag, model="SP", kind="R", I=70, beds="(10,7)", cost=1, seed=1, time_limit=secs, solver="CPLEX 20.1 (NEOS)",
               threads=nm["threads"], neos_job=nm["job"], instance=instance_record(inst), run=solution_record(inst, r), wall=time.time() - t)
    (out / f"{tag}.json").write_text(json.dumps(rec))
