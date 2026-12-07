"""Paired experiment suites.

    python experiments.py main        --seeds 40 --out results/main
    python experiments.py sensitivity --seeds 30 --out results/sensitivity

A job is a dict of run_trial keyword arguments plus:
    arm    the planner ("selfish", "value", "equal", "central")
    cond   the condition within which the planners are compared
Every planner in a condition sees the same scenario and the same seed. Trials
already present in <out>/trials.csv are skipped, so an interrupted run can be
resumed.

Each planner also solves a second game at every planning round from the same
state and initial plans, which is evaluated but never executed. Columns
sm_*_plan and sm_*_second hold the round-averaged values of the executed and
second plans, so (plan - second) is a state-matched comparison.
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from src.metrics import closed_loop_metrics, value_classes
from src.simulation import make_scenario, run_trial

# planner -> run_trial keyword arguments (second: the game solved for the state-matched comparison)
ARMS = {
    "selfish": dict(relatedness="selfish", second="value"),
    "value": dict(relatedness="value", second="selfish", hessian=True),
    "equal": dict(relatedness="equal", second="selfish"),
    "central": dict(relatedness="value", method="centralized", second="value"),
}


def worker(job):
    job = dict(job)
    arm, cond, seed = job.pop("arm"), job.pop("cond"), job["seed"]
    n_hazards = job.pop("n_hazards", 2)
    lam = job.pop("lam")
    starts, hazards = make_scenario(seed, n=len(lam), n_hazards=n_hazards)
    kw = dict(ARMS[arm])
    kw.update(job)
    hist, logs, env = run_trial(lam, starts=starts, hazards=hazards, **kw)
    row = {"cond": cond, "arm": arm, "seed": seed, "lam": json.dumps(list(lam))}
    row.update(closed_loop_metrics(hist, lam, env, kw.get("beta", 3.0)))
    row.update({
        "rounds_at_cap": float(np.mean([l["sweeps"] >= 8 for l in logs])),
        "sweeps_per_round": float(np.mean([l["sweeps"] for l in logs])),
        "grad_evals_per_round": float(np.mean([l["n_grad"] for l in logs])),
        "plan_time_per_round_s": float(np.mean([l["time"] for l in logs])),
        "residual_median": float(np.median([l["residual"] for l in logs])),
        "residual_max": float(np.max([l["residual"] for l in logs])),
        "phi_largest_decrease": float(max(max(float(np.max(-np.diff(l["phi"]))) for l in logs), 0.0)),
    })
    hi, lo = value_classes(lam)
    for key, f in (("phi", lambda e: e["phi"]), ("usum", lambda e: e["usum"]),
                   ("uhigh", lambda e: float(e["u"][hi].mean())), ("ulow", lambda e: float(e["u"][lo].mean())),
                   ("info", lambda e: e["information"]),
                   ("expohigh", lambda e: float(e["exposure"][hi].mean())),
                   ("expolow", lambda e: float(e["exposure"][lo].mean()))):
        row[f"sm_{key}_plan"] = float(np.mean([f(l["plan"]) for l in logs]))
        row[f"sm_{key}_second"] = float(np.mean([f(l["second"]) for l in logs]))
    d = np.array([l["plan"]["phi"] - l["second"]["phi"] for l in logs])
    row["sm_plan_wins"] = float(np.mean(d > 0))
    row["sm_second_wins"] = float(np.mean(d < 0))
    if "hess_max" in logs[0]:
        row["hess_negdef_share"] = float(np.mean([l["hess_max"] < 0 for l in logs]))
    return row


# ----------------------------------------------------------------------------- suites
PROFILES = {"10-10-10-10": [10.0] * 4, "50-50-10-10": [50.0, 50.0, 10.0, 10.0],
            "10-10-1-1": [10.0, 10.0, 1.0, 1.0], "50-10-10-10": [50.0, 10.0, 10.0, 10.0]}


def suite_main(seeds):
    """Four value profiles, all planners. Only ratios of values matter."""
    jobs = []
    for cond, lam in PROFILES.items():
        hetero = len(set(lam)) > 1
        for arm in ["selfish", "value", "central"] + (["equal"] if hetero else []):
            for s in range(seeds):
                jobs.append(dict(arm=arm, cond=cond, seed=s, lam=lam))
    return jobs


def suite_sensitivity(seeds):
    """One-at-a-time variations around lambda = [50, 50, 10, 10], and one ablation in which each
    robot is credited with its own marginal information instead of the information of the team."""
    base = dict(lam=[50.0, 50.0, 10.0, 10.0])
    variations = {"baseline": {}}
    for c in (10.0, 40.0):
        variations[f"kappa={c:g}"] = dict(kappa=c)
    for b in (0.0, 1.0, 10.0):
        variations[f"beta={b:g}"] = dict(beta=b)
    for a in (0.0, 5.0, 20.0):
        variations[f"alpha={a:g}"] = dict(alpha=a)
    for sr in (0.05, 0.2):
        variations[f"sigmaR={sr}"] = dict(sigma_redundancy=sr)
    for sk in (0.07, 0.15):
        variations[f"sigmaK={sk}"] = dict(sigma_k=sk)
    for T in (2, 5):
        variations[f"T={T}"] = dict(T=T)
    for nh in (1, 3):
        variations[f"hazards={nh}"] = dict(n_hazards=nh)
    for ratio in (2.0, 25.0):
        variations[f"ratio={ratio:g}"] = dict(lam=[10.0 * ratio] * 2 + [10.0] * 2)
    for nn in (2, 6, 8):
        variations[f"n={nn}"] = dict(lam=[50.0] * (nn // 2) + [10.0] * (nn // 2))
    variations["info=marginal"] = dict(information="marginal")
    jobs = []
    for cond, over in variations.items():
        for arm in ("selfish", "value", "equal"):
            for s in range(seeds):
                job = dict(base)
                job.update(over)
                job.update(arm=arm, cond=cond, seed=s)
                jobs.append(job)
    return jobs


SUITES = {"main": suite_main, "sensitivity": suite_sensitivity}


def run_jobs(jobs, out, workers):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "trials.csv"
    old = []
    if path.exists() and path.stat().st_size > 0:
        with path.open() as fh:
            old = list(csv.DictReader(fh))
    done = {(r["cond"], r["arm"], int(r["seed"])) for r in old}
    todo = [j for j in jobs if (j["cond"], j["arm"], j["seed"]) not in done]
    print(f"{len(jobs)} jobs, {len(done)} already done, running {len(todo)} on {workers} workers", flush=True)
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(worker, j) for j in todo]
        for k, fut in enumerate(as_completed(futs), 1):
            rows.append(fut.result())
            if k % 100 == 0:
                print(f"  {k}/{len(todo)}", flush=True)
    if rows:
        allrows = old + rows
        fields = list(dict.fromkeys(k for r in allrows for k in r))   # planners log different columns
        with path.open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=fields)
            w.writeheader()
            w.writerows(allrows)
    return path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("suite", choices=sorted(SUITES))
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    print("wrote", run_jobs(SUITES[args.suite](args.seeds), args.out, args.workers))
