"""Solve a ``Model`` with CPLEX on the NEOS Server (https://neos-server.org), through its web form on port 443
(the XML-RPC interface on port 3333 is not reachable from every network).

The model is sent as free MPS (columns c0..c{n-1}), with a CPLEX options file (time limit, MIP gap, threads).  The
returned CPLEX log gives the status, objective and best bound; the solution values come from the returned .sol file.
NEOS requires an e-mail address for CPLEX jobs (forwarded to IBM): it is read from the NEOS_EMAIL environment
variable or ~/.neos_email (written by the user) and never stored here.  NEOS is a public queue: submissions are not confidential.
"""
from __future__ import annotations

import io
import os
import re
import tempfile
import time
import zipfile
from typing import Optional, Sequence

import numpy as np
import requests

BASE = "https://neos-server.org/neos"
_CA = "/root/.ccr/ca-bundle.crt" if os.path.exists("/root/.ccr/ca-bundle.crt") else True
_HDR = {"User-Agent": "esassp-neos-client/1.0"}      # NEOS refuses the default python-requests agent


def contact_email() -> Optional[str]:
    """NEOS_EMAIL, else the first address found in the file named by NEOS_EMAIL_FILE (any text/RTF file the user
    provided), else in ~/.neos_email.  Never written by this package."""
    e = os.environ.get("NEOS_EMAIL")
    if e:
        return e.strip()
    for f in (os.environ.get("NEOS_EMAIL_FILE"), os.path.expanduser("~/.neos_email")):
        if f and os.path.exists(f):
            m = re.search(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", open(f, errors="ignore").read())
            if m:
                return m.group(0)
    return None


def submit(mps_path: str, options: str, email: str, short: bool = False, mst_path: Optional[str] = None):
    files = {"field.1": ("model.mps", open(mps_path, "rb")), "field.2": ("options.txt", options.encode())}
    if mst_path:
        files["field.5"] = ("start.mst", open(mps_path if False else mst_path, "rb"))
    data = {"field.9": "yes", "email": email, "category": "milp", "solver": "CPLEX", "inputMethod": "MPS"}
    if short:
        data["priority"] = "short"
    r = requests.post(f"{BASE}/cgi-bin/nph-neos-solver.cgi", files=files, data=data, timeout=600, verify=_CA, headers=_HDR)
    m = re.search(r"Job#\s*:\s*(\d+).*?Password\s*:\s*(\w+)", re.sub(r"<[^>]*>", "", r.text), re.S)
    if not m:
        raise RuntimeError("NEOS submission failed: " + re.sub(r"<[^>]*>", " ", r.text)[:500])
    return int(m.group(1)), m.group(2)


def _job_url(job: int, pw: str) -> str:
    return f"{BASE}/jobs/{job // 10000 * 10000}/{job}.html"


def wait(job: int, pw: str, timeout: float, poll: float = 30.0, log=None) -> str:
    """Poll until the job's result page shows the end of the CPLEX run; returns the plain-text log."""
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            r = requests.get(_job_url(job, pw), timeout=60, verify=_CA, headers=_HDR)
            if r.status_code == 200 and "Additional Output" in r.text or ("End      :" in r.text and "CPLEX>" in r.text):
                import html
                return html.unescape(re.sub(r"<[^>]*>", "", r.text))
        except requests.RequestException:
            pass
        time.sleep(poll)
    raise TimeoutError(f"NEOS job {job} not finished after {timeout:.0f}s")


def solution(job: int, pw: str, n: int) -> Optional[np.ndarray]:
    r = requests.get(f"{BASE}/jobs/{job // 10000 * 10000}/{job}-{pw}-solver-output.zip", timeout=300, verify=_CA, headers=_HDR)
    if r.status_code != 200:
        return None
    z = zipfile.ZipFile(io.BytesIO(r.content))
    sols = [x for x in z.namelist() if x.endswith(".sol")]
    if not sols:
        return None
    txt = z.read(sols[0]).decode()
    x = np.zeros(n)
    for name, val in re.findall(r'<variable name="c(\d+)" index="\d+" value="([^"]+)"', txt):
        x[int(name)] = float(val)
    return x


def parse_log(txt: str, gap: float, abs_gap: float = 1e-6):
    """(status, objective, best bound, solve seconds, threads) from a CPLEX interactive log."""
    status = "unknown"; obj = float("inf"); bound = -float("inf"); secs = float("nan"); thr = None
    m = re.search(r"(MIP - [^:\n]+):\s*Objective\s*=\s*([-+0-9.eE]+)", txt)
    if m:
        status, obj = m.group(1).strip(), float(m.group(2))
    m = re.search(r"Current MIP best bound\s*=\s*([-+0-9.eE]+)", txt)
    if m:
        bound = float(m.group(1))
    elif "optimal" in status.lower() and np.isfinite(obj):
        bound = obj - max(gap * abs(obj), abs_gap)            # CPLEX stopped within its relative gap
    m = re.search(r"Solution time\s*=\s*([0-9.]+)\s*sec", txt)
    if m:
        secs = float(m.group(1))
    m = re.search(r"Parallel b&c, (\d+) threads", txt) or re.search(r"CPXPARAM_Threads\s+(\d+)", txt)
    if m:
        thr = int(m.group(1))
    if re.search(r"infeasible", status, re.I):
        status = "infeasible"
    return status, obj, bound, secs, thr


def solve_model(model, time_limit: float, gap: float, threads: int = 16, abs_gap: float = 1e-6, log=None,
                queue_timeout: float = 4 * 3600.0, workdir: Optional[str] = None):
    """Solve ``model`` (esassp.milp.Model) with CPLEX on NEOS.  Returns esassp.milp.MilpResult with .neos = dict(job,
    password, cplex_seconds, threads, log)."""
    from .milp import MilpResult
    email = contact_email()
    if not email:
        raise RuntimeError("NEOS needs a contact e-mail for CPLEX jobs: set NEOS_EMAIL or write it to ~/.neos_email")
    wd = workdir or tempfile.mkdtemp(prefix="neos_")
    mps = os.path.join(wd, "model.mps")
    model.write_mps_compact(mps)
    opts = (f"set timelimit {float(time_limit):.0f}\nset mip tolerances mipgap {gap}\n"
            f"set mip tolerances absmipgap {abs_gap}\nset threads {int(threads)}\n")
    t0 = time.time()
    job, pw = submit(mps, opts, email, short=time_limit <= 240)
    if log:
        log(f"NEOS job {job} password {pw} submitted ({os.path.getsize(mps) / 1e6:.1f} MB MPS)")
    txt = wait(job, pw, timeout=time_limit + queue_timeout)
    status, obj, bound, secs, thr = parse_log(txt, gap, abs_gap)
    x = solution(job, pw, model.n_vars)
    if x is not None:
        obj = float(np.dot(model.cost, x))                    # true objective of the returned vector
        bound = min(bound, obj)
    res = MilpResult(status, obj if x is not None else float("inf"), bound, x, secs, (obj - bound) / max(abs(obj), 1e-9)
                     if x is not None and np.isfinite(bound) else float("inf"))
    res.neos = dict(job=job, password=pw, cplex_seconds=secs, threads=thr, wall=time.time() - t0, log=txt)
    return res
