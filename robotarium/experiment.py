"""Robotarium experiment: the planner of the paper driving GTernal robots.

One run executes one planner (selfish, value-based, or equal-weight) in one
scenario. The planner, the utility, and the initialization of the plans are
those of the simulation study (src/). The differences from src/simulation.py
are the ones that hardware forces:

* A waypoint is executed by a proportional position controller with the
  Robotarium barrier certificate. All robots switch to their next waypoint
  together, when every robot is within `tolerance` of its waypoint (or after a
  timeout, or when the barrier certificate holds the team still).
* The position recorded for an executed step is the measured position at that
  switch, not the planned waypoint. The coverage history and the next planning
  round use the measured positions.
* Waypoints are confined to `box`, which is smaller than the domain of the
  utility so that the robots stay clear of the edge of the testbed.

Run in the Robotarium simulator from the repository root, with the simulator
on the Python path:

    python robotarium/experiment.py --relatedness value

The Robotarium accepts a flat set of files, so robotarium/build_submission.py
writes each run as one self-contained file to upload.
"""
import json
import os  # repo-only (lines with this mark are left out of the submission files)
import sys  # repo-only
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo-only

import rps.robotarium as robotarium
from rps.utilities.barrier_certificates import create_si_barrier_certificate_with_boundary
from rps.utilities.controllers import create_si_position_controller
from rps.utilities.transformations import create_si_to_uni_mapping

from src.metrics import closed_loop_metrics
from src.model import Model
from src.planner import solve
from src.simulation import make_env, make_scenario, warm_start

CONFIG = {
    "name": "fixed_value",
    "relatedness": "value",            # "selfish", "value", or "equal"
    "lam": [50.0, 50.0, 10.0, 10.0],   # robot values
    "scenario": "fixed",               # "fixed" (Fig. 1 of the paper) or "random"
    "seed": 0,                         # scenario (if random) and initialization noise
    # utility and planner: the baseline values of the simulation study
    "beta": 3.0, "alpha": 10.0, "kappa": 20.0,
    "T": 3, "dmax": 0.2, "n_steps": 40, "max_sweeps": 8, "max_inner": 30,
    # execution on the robots
    "box": [-1.4, 1.4, -0.85, 0.85],   # waypoint limits [xmin, xmax, ymin, ymax]
    "speed": 0.11,                     # m/s, limit of the commanded speed
    "gain": 1.0,                       # proportional gain of the position controller
    "tolerance": 0.02,                 # m, a waypoint counts as reached within this distance
    "max_steps_per_waypoint": 300,     # control steps (about 10 s) before a timeout
    "stall_steps": 45,                 # control steps of a motionless team before moving on
    "safety_radius": 0.22,             # m, barrier certificate (between projected points)
    "projection_distance": 0.05,       # m, the controlled point is this far ahead of the axle
    "time_limit": 780.0,               # s of wall-clock time; the Robotarium allows 900 s
    "show_figure": True,
    "sim_in_real_time": True,
    "skip_initialization": False,      # simulator only: start at the initial poses
}

COLORS = ["tab:blue", "tab:orange", "tab:red", "tab:green", "tab:purple",
          "tab:brown", "tab:pink", "tab:gray", "tab:olive", "tab:cyan"]
REACHED, TIMEOUT, STALLED = 0, 1, 2


class Display:
    """Projected on the testbed: residual uncertainty, hazards, plans, and paths."""

    def __init__(self, r, env, model, cfg, xs):
        self.ax = r._axes_handle
        self.fig = r._fig
        self.env, self.model, self.s2 = env, model, env.sigma_k ** 2
        self.rho = np.zeros(len(env.grid_points))
        n = len(cfg["lam"])
        extent = [env.xlim[0], env.xlim[1], env.ylim[0], env.ylim[1]]
        self.image = self.ax.imshow(np.ones(env.X.shape), extent=extent, origin="lower", cmap="viridis",
                                    vmin=0.0, vmax=1.0, alpha=0.7, zorder=-10)
        mu = model.mu(env.grid_points).reshape(env.X.shape)
        self.ax.contour(env.X, env.Y, mu, levels=5, colors="red", linewidths=1.5, alpha=0.85, zorder=-8)
        self.paths, self.plans, self.labels = [], [], []
        for i in range(n):
            c = COLORS[i % len(COLORS)]
            self.paths.append(self.ax.plot([], [], "-", color=c, linewidth=2.5, zorder=-4)[0])
            self.plans.append(self.ax.plot([], [], "--s", color=c, linewidth=1.5, markersize=5,
                                           markerfacecolor="none", zorder=-3)[0])
            self.labels.append(self.ax.text(xs[0, i] + 0.09, xs[1, i] + 0.09, f"{cfg['lam'][i]:g}",
                                            color="black", fontsize=11, fontweight="bold", zorder=5))
        self.ax.text(env.xlim[0] + 0.03, env.ylim[1] - 0.03, "planner: " + cfg["relatedness"],
                     color="white", fontsize=11, fontweight="bold", ha="left", va="top", zorder=5)

    def visited(self, X, H):
        """Add the positions X (n, 2) to the coverage and redraw the paths from H."""
        self.rho += self.model._K(self.env.grid_points, X, self.s2).sum(1)
        self.image.set_data(np.exp(-self.rho).reshape(self.env.X.shape))
        path = np.stack(H, axis=1)
        for i, line in enumerate(self.paths):
            line.set_data(path[i, :, 0], path[i, :, 1])

    def planned(self, X, P):
        for i, line in enumerate(self.plans):
            line.set_data(np.r_[X[i, 0], P[i, :, 0]], np.r_[X[i, 1], P[i, :, 1]])

    def moved(self, xs):
        for i, label in enumerate(self.labels):
            label.set_position((xs[0, i] + 0.09, xs[1, i] + 0.09))


def run(cfg):
    lam = [float(v) for v in cfg["lam"]]
    n, T, dmax = len(lam), int(cfg["T"]), float(cfg["dmax"])
    starts, hazards = make_scenario(cfg["seed"], n=n, randomize=cfg["scenario"] == "random")
    env = make_env(hazards)
    kw = dict(alpha=cfg["alpha"], kappa=cfg["kappa"])
    model = Model(env, lam, cfg["beta"], relatedness=cfg["relatedness"], **kw)
    welfare = Model(env, lam, cfg["beta"], relatedness="value", **kw)      # evaluates Phi
    lo = np.array([cfg["box"][0], cfg["box"][2]])
    hi = np.array([cfg["box"][1], cfg["box"][3]])
    rng = np.random.default_rng(cfg["seed"])
    print("CONFIG " + json.dumps(cfg))
    print("STARTS " + json.dumps(np.round(starts, 4).tolist()))
    print("HAZARDS " + json.dumps(hazards))

    # The controlled point of a robot is `projection_distance` ahead of its axle.
    # The initial poses put that point on the starting position, heading along +x.
    d = float(cfg["projection_distance"])
    initial = np.zeros((3, n))
    initial[:2] = starts.T
    initial[0] -= d
    r = robotarium.Robotarium(number_of_robots=n, show_figure=bool(cfg["show_figure"]),
                              initial_conditions=initial, sim_in_real_time=bool(cfg["sim_in_real_time"]),
                              skip_initialization=bool(cfg["skip_initialization"]))
    controller = create_si_position_controller(x_velocity_gain=cfg["gain"], y_velocity_gain=cfg["gain"],
                                               velocity_magnitude_limit=cfg["speed"])
    # The certificate bounds the speed by an octagon inscribed in its magnitude limit. The limit is
    # set so that the octagon contains every nominal command, and the speed bound never intervenes.
    barrier = create_si_barrier_certificate_with_boundary(
        safety_radius=cfg["safety_radius"], magnitude_limit=1.02 * cfg["speed"] / np.cos(np.pi / 8),
        boundary_points=np.array(r.BOUNDARIES, dtype=float))
    si_to_uni, uni_to_si = create_si_to_uni_mapping(projection_distance=d)
    ids = np.arange(n)

    log = {"config": dict(cfg), "starts": starts, "hazards": hazards,
           "t": [], "pose": [], "goal": [], "dxi_nominal": [], "dxi_safe": [], "dxu": [], "step_of": [],
           "target": [], "arrival_reason": [], "arrival_control_step": [], "arrival_time": [],
           "plan": [], "plan_initial": [], "plan_start": [], "plan_time": [], "plan_sweeps": [],
           "plan_n_grad": [], "plan_residual": [], "plan_phi": [], "plan_control_step": []}

    t0 = time.time()
    x = r.get_poses()
    xs = uni_to_si(x)
    H = [xs.T.copy()]
    show = Display(r, env, model, cfg, xs) if cfg["show_figure"] else None
    if show:
        show.visited(H[0], H)

    def advance(dxu):
        """Send the velocities, step, and return the new poses."""
        r.set_velocities(ids, dxu)
        r.step()
        x_new = r.get_poses()
        return x_new, uni_to_si(x_new)

    P_prev = X_prev = None
    k = 0
    out_of_time = False
    try:
        while k < cfg["n_steps"] and not out_of_time:
            x, xs = advance(np.zeros((2, n)))          # hold still while planning
            X = xs.T.copy()
            hist = np.vstack(H)
            model.set_history(hist)
            welfare.set_history(hist)
            P0 = warm_start(model, X, P_prev, X_prev, H, T, dmax, lo, hi, rng)
            tp = time.perf_counter()
            P, plog = solve(model, P0, X, lo, hi, dmax, max_sweeps=cfg["max_sweeps"], max_inner=cfg["max_inner"])
            plan_time = time.perf_counter() - tp
            log["plan"].append(P.copy())
            log["plan_initial"].append(P0.copy())
            log["plan_start"].append(X.copy())
            log["plan_time"].append(plan_time)
            log["plan_sweeps"].append(plog["sweeps"])
            log["plan_n_grad"].append(plog["n_grad"])
            log["plan_residual"].append(plog["residual"])
            log["plan_phi"].append(welfare.potential(P))
            log["plan_control_step"].append(len(log["t"]))
            print(f"round {len(log['plan'])}: step {k}, planning {plan_time:.3f} s, {plog['sweeps']} sweeps")
            if show:
                show.planned(X, P)
            P_prev, X_prev = P, X

            for e in range(T):
                if k >= cfg["n_steps"]:
                    break
                goal = P[:, e].T.copy()
                reason, stall = TIMEOUT, 0
                for _ in range(int(cfg["max_steps_per_waypoint"])):
                    if np.all(np.linalg.norm(goal - xs, axis=0) <= cfg["tolerance"]):
                        reason = REACHED
                        break
                    nominal = controller(xs, goal)
                    safe = barrier(nominal, xs)
                    dxu = si_to_uni(safe, x)
                    log["t"].append(time.time() - t0)
                    log["pose"].append(x.copy())
                    log["goal"].append(goal)
                    log["dxi_nominal"].append(nominal.copy())
                    log["dxi_safe"].append(safe.copy())
                    log["dxu"].append(dxu.copy())
                    log["step_of"].append(k)
                    x, xs = advance(dxu)
                    if show:
                        show.moved(xs)
                    stall = stall + 1 if np.max(np.linalg.norm(safe, axis=0)) < 0.01 else 0
                    if stall >= cfg["stall_steps"]:
                        reason = STALLED
                        break
                H.append(xs.T.copy())
                k += 1
                log["target"].append(goal.T.copy())
                log["arrival_reason"].append(reason)
                log["arrival_control_step"].append(len(log["t"]))
                log["arrival_time"].append(time.time() - t0)
                if show:
                    show.visited(H[-1], H)
                if time.time() - t0 > cfg["time_limit"]:
                    out_of_time = True
                    print(f"time limit reached after {k} executed steps")
                    break
        x, xs = advance(np.zeros((2, n)))
    finally:
        out = {key: (np.array(val) if isinstance(val, list) and key != "hazards" else val)
               for key, val in log.items()}
        out["history"] = np.stack(H, axis=1)           # (n, executed steps + 1, 2), measured
        out["duration"] = time.time() - t0
        np.save(cfg["name"] + ".npy", np.array(out, dtype=object), allow_pickle=True)
        print("saved " + cfg["name"] + ".npy")

    hist = out["history"]
    if hist.shape[1] > 1:
        metrics = closed_loop_metrics(hist, lam, env, cfg["beta"])
        err = np.linalg.norm(hist[:, 1:] - np.transpose(out["target"], (1, 0, 2)), axis=2)
        moved = np.linalg.norm(out["dxi_nominal"] - out["dxi_safe"], axis=1)
        metrics.update({
            "executed_steps": int(hist.shape[1] - 1),
            "duration_s": float(out["duration"]),
            "tracking_error_mean": float(err.mean()),
            "tracking_error_max": float(err.max()),
            "waypoints_not_reached": int(np.sum(out["arrival_reason"] != REACHED)),
            # The certificate's solver is accurate to a few mm/s, so smaller changes are not counted.
            "barrier_active_share": float(np.mean(moved > 0.01)),
            "barrier_change_mean": float(moved.mean()),
            "planning_time_mean": float(np.mean(out["plan_time"])),
            "planning_time_max": float(np.max(out["plan_time"])),
        })
        print("METRICS " + json.dumps(metrics))
    r.debug()
    return out


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--name")
    ap.add_argument("--relatedness", choices=["selfish", "value", "equal"])
    ap.add_argument("--scenario", choices=["fixed", "random"])
    ap.add_argument("--seed", type=int)
    ap.add_argument("--lam", type=float, nargs="+")
    ap.add_argument("--n-steps", type=int, dest="n_steps")
    ap.add_argument("--no-figure", action="store_true")
    ap.add_argument("--fast", action="store_true", help="simulator only: do not wait for real time")
    ap.add_argument("--skip-initialization", action="store_true", help="simulator only")
    args, _ = ap.parse_known_args()
    cfg = dict(CONFIG)
    for key in ("name", "relatedness", "scenario", "seed", "lam", "n_steps"):
        if getattr(args, key) is not None:
            cfg[key] = getattr(args, key)
    if args.name is None and (args.relatedness or args.scenario or args.seed is not None):
        cfg["name"] = (cfg["scenario"] if cfg["scenario"] == "fixed" else f"random{cfg['seed']}") + "_" + cfg["relatedness"]
    if args.no_figure:
        cfg["show_figure"] = False
    if args.fast:
        cfg["sim_in_real_time"] = False
    if args.skip_initialization:
        cfg["skip_initialization"] = True
    run(cfg)
