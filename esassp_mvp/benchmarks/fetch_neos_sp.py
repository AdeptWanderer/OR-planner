"""Fetch a finished NEOS SP job (job/password from paper_scale/R70_10-7_c1_s1_SP_neos.log) and write its record.
usage: python benchmarks/fetch_neos_sp.py"""
import json, re, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import requests
from esassp import Params, paper_instance
from esassp.sp import build_sp
from esassp import neos
from esassp.experiment import instance_record, solution_record
from esassp.result import Result
out = Path(__file__).resolve().parent / "paper_scale"; tag = "R70_10-7_c1_s1_SP_neos"
m_ = re.findall(r"NEOS job (\d+) password (\w+)", (out / f"{tag}.log").read_text())
job, pw = int(m_[-1][0]), m_[-1][1]
r = requests.get(neos._job_url(job, pw), timeout=60, verify=neos._CA, headers=neos._HDR)
import html as H
txt = H.unescape(re.sub(r"<[^>]*>", "", r.text))
if "CPLEX>" not in txt:
    print("job", job, "not finished yet"); sys.exit(1)
(out / f"{tag}.cplex.log").write_text(txt)
inst = paper_instance("R", 70, beds="(10,7)", cost=1, seed=1)
m, fs, N = build_sp(inst, Params(n_scenarios=50, seed=1))
st, obj, bound, secs, thr = neos.parse_log(txt, 1e-4)
x = neos.solution(job, pw, m.n_vars)
print("status", st, "obj", obj, "bound", bound, "cplex seconds", secs, "threads", thr)
if x is not None:
    obj = float(m.cost @ x) if hasattr(m.cost, "__matmul__") else float(sum(c * v for c, v in zip(m.cost, x)))
    sol = fs.extract(x)
    res = Result("SP", sol, obj, min(bound, obj), max(0.0, (obj - bound) / abs(obj)), secs, st)
    rec = dict(tag=tag, model="SP", kind="R", I=70, beds="(10,7)", cost=1, seed=1, time_limit=7200, solver="CPLEX 20.1 (NEOS)",
               threads=thr, neos_job=job, instance=instance_record(inst), run=solution_record(inst, res))
    (out / f"{tag}.json").write_text(json.dumps(rec))
    print("scheduled", int((sol.block >= 0).sum()), "gap", res.gap)
