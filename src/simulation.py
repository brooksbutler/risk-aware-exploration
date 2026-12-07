"""Scenarios, initialization of the plans, and the receding-horizon loop."""
from time import perf_counter

import numpy as np

from src.environment import Environment
from src.model import Model
from src.planner import project, solve, solve_centralized

# fixed scenario (Fig. 1 of the paper)
STARTS = np.array([[-1.0, 0.0], [1.0, 0.0], [0.0, 0.5], [0.0, -0.5]])
HAZARDS = [([0.5, 0.5], 0.3), ([-0.5, -0.3], 0.5)]


def make_env(hazards=None, sigma_k=0.1, xlim=(-1.5, 1.5), ylim=(-1.0, 1.0), resolution=40):
    env = Environment(xlim=xlim, ylim=ylim, resolution=resolution)
    env.sigma_k = sigma_k
    for c, s in (HAZARDS if hazards is None else hazards):
        env.add_hazard(c, s)
    return env


def make_scenario(seed, n=4, randomize=True, n_hazards=2, xlim=(-1.5, 1.5), ylim=(-1.0, 1.0)):
    """Initial positions and hazards. randomize=False returns the fixed scenario (n = 4)."""
    if not randomize:
        assert n == 4
        return STARTS.copy(), list(HAZARDS)
    rng = np.random.default_rng(10_000 + seed)
    lo = np.array([xlim[0], ylim[0]]) + 0.15
    hi = np.array([xlim[1], ylim[1]]) - 0.15
    starts = []
    while len(starts) < n:
        c = rng.uniform(lo, hi)
        if all(np.linalg.norm(c - s) > 0.3 for s in starts):
            starts.append(c)
    hazards = [(rng.uniform(lo, hi).tolist(), float(rng.uniform(0.25, 0.5))) for _ in range(n_hazards)]
    return np.array(starts), hazards


def warm_start(model, X, P_prev, X_prev, H, T, dmax, lo, hi, rng, noise=0.02):
    """Initial plans for one planning round, identical for every planner: heading
    toward the centroid of the most uncertain 1% of the map, short-range
    repulsion from neighbors, 20% inertia from the previous plan with a small
    random perturbation, a plain straight line when stuck or near the boundary,
    then projection onto the feasible set."""
    n = model.n
    xi = np.exp(-model.rho_hist)
    k = max(1, int(0.01 * len(xi)))
    idx = np.argpartition(xi, -k)[-k:]
    centroid = np.average(model.grid[idx], axis=0, weights=xi[idx])
    steps = np.arange(1, T + 1)[:, None]
    P = np.zeros((n, T, 2))
    for i in range(n):
        d = centroid - X[i]
        nd = np.linalg.norm(d)
        if nd < 1e-6:
            d = rng.standard_normal(2)
            nd = np.linalg.norm(d)
        d = d / (nd + 1e-8)
        for j in range(n):
            if j != i:
                diff = X[i] - X[j]
                dist = np.linalg.norm(diff)
                if dist < 0.4:
                    d = d + diff / (dist ** 2 + 1e-6)
        d = d / (np.linalg.norm(d) + 1e-8)
        stuck = len(H) >= 3 and np.linalg.norm(H[-1][i] - H[-2][i]) < 1e-3
        near = bool(np.any(np.abs(X[i] - lo) < 0.05) or np.any(np.abs(X[i] - hi) < 0.05))
        if P_prev is None or stuck or near:
            P[i] = X[i] + dmax * steps * d
        else:
            old = P_prev[i][-1] - X_prev[i]
            no = np.linalg.norm(old)
            old = old / no if no > 1e-6 else d
            b = 0.2 * old + 0.8 * d
            b = b / (np.linalg.norm(b) + 1e-8)
            P[i] = X[i] + dmax * steps * b + noise * rng.standard_normal((T, 2))
        P[i] = project(P[i], X[i], lo, hi, dmax)
    return P


def run_trial(lam, relatedness, seed=0, beta=3.0, alpha=10.0, kappa=20.0, n_steps=40, T=3, dmax=0.2,
              max_sweeps=8, max_inner=30, starts=None, hazards=None, sigma_k=0.1, sigma_redundancy=None,
              information="team", method="sequential", second=None, hessian=False):
    """Receding-horizon exploration: plan T waypoints, execute them all, replan.

    Returns (hist, logs, env), where hist has shape (n, n_steps + 1, 2).

    second: if set, a second game with that relatedness is solved at every
    planning round from the same state and the same initial plans. Its plan is
    evaluated but never executed, which gives a state-matched comparison of the
    two games (log["plan"] versus log["second"])."""
    rng = np.random.default_rng(seed)
    env = make_env(hazards, sigma_k=sigma_k)
    lo = np.array([env.xlim[0], env.ylim[0]])
    hi = np.array([env.xlim[1], env.ylim[1]])
    kw = dict(alpha=alpha, kappa=kappa, information=information, sigma_redundancy=sigma_redundancy)
    model = Model(env, lam, beta, relatedness=relatedness, **kw)
    welfare = Model(env, lam, beta, relatedness="value", **kw)     # evaluates Phi and the utilities
    other = Model(env, lam, beta, relatedness=second, **kw) if second is not None else None
    X = np.array(STARTS if starts is None else starts, dtype=float)
    H = [X.copy()]
    P_prev = X_prev = None
    logs = []
    k = 0

    def evaluate(Pq):
        info, red, expo, team = welfare.components(Pq)
        u = info - welfare.alpha * red - welfare.kappa * expo
        return {"phi": float(welfare.lam @ u), "usum": float(np.sum(u)), "u": u,
                "information": team, "exposure": expo}

    while k < n_steps:
        model.set_history(np.vstack(H))
        welfare.set_history(np.vstack(H))
        P = warm_start(model, X, P_prev, X_prev, H, T, dmax, lo, hi, rng)
        P_init = P.copy()
        t0 = perf_counter()
        if method == "centralized":
            P, log = solve_centralized(model, P, X, lo, hi, dmax, max_iter=max_sweeps * max_inner)
        else:
            P, log = solve(model, P, X, lo, hi, dmax, max_sweeps=max_sweeps, max_inner=max_inner)
        log["time"] = perf_counter() - t0
        log["plan"] = evaluate(P)
        if hessian:
            # Hessian of Phi over all planned waypoints, by central differences of the gradient
            def grad_all(Q):
                return np.stack([welfare.grad_potential(Q, i) for i in range(welfare.n)]).ravel()
            dim, h = P.size, 1e-5
            Hm = np.zeros((dim, dim))
            for c in range(dim):
                e = np.zeros(dim)
                e[c] = h
                Hm[:, c] = (grad_all(P + e.reshape(P.shape)) - grad_all(P - e.reshape(P.shape))) / (2 * h)
            ev = np.linalg.eigvalsh(0.5 * (Hm + Hm.T))
            log["hess_max"], log["hess_min"] = float(ev[-1]), float(ev[0])
        if other is not None:
            other.set_history(np.vstack(H))
            Ps, _ = solve(other, P_init, X, lo, hi, dmax, max_sweeps=max_sweeps, max_inner=max_inner)
            log["second"] = evaluate(Ps)
        logs.append(log)
        P_prev, X_prev = P, X.copy()
        for e in range(T):
            if k >= n_steps:
                break
            X = P[:, e].copy()
            H.append(X.copy())
            k += 1
    return np.stack(H, axis=1), logs, env
