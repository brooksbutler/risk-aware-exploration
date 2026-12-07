"""Checks of the model and the planner. Run from the repository root:

    python tests/test_model.py
"""
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.environment import Environment
from src.model import Model
from src.planner import is_feasible, project, solve, solve_centralized

FAILS = []
RELATEDNESS = ("value", "selfish", "equal")
INFORMATION = ("team", "marginal")
LO, HI, DMAX = np.array([-1.5, -1.0]), np.array([1.5, 1.0]), 0.2
X0 = np.array([[-1.0, 0.0], [1.0, 0.0], [0.0, 0.5], [0.0, -0.5]])


def report(name, err, tol):
    ok = err <= tol
    print(f"{'PASS' if ok else 'FAIL'}  {name:72s} err={err:.3e} (tol {tol:.0e})")
    if not ok:
        FAILS.append(name)


def make_env():
    env = Environment()
    env.add_hazard([0.5, 0.5], 0.3)
    env.add_hazard([-0.5, -0.3], 0.5)
    return env


def random_setup(rng, n=4, T=3):
    centers = rng.uniform([-0.6, -0.4], [0.6, 0.4], size=(n, 2))
    P = centers[:, None, :] + 0.12 * rng.standard_normal((n, T, 2))
    P[1] = P[0] + 0.06 * rng.standard_normal((T, 2))        # strong overlap between two robots
    hist = rng.uniform([-1.0, -0.7], [1.0, 0.7], size=(25, 2))
    hist[:6] = P[0, 0] + 0.1 * rng.standard_normal((6, 2))  # history near the plans
    return P, hist


def fd_grad(f, P, i, eps=1e-6):
    g = np.zeros_like(P[i])
    for t in range(P.shape[1]):
        for c in range(2):
            Pp, Pm = P.copy(), P.copy()
            Pp[i, t, c] += eps
            Pm[i, t, c] -= eps
            g[t, c] = (f(Pp) - f(Pm)) / (2 * eps)
    return g


def rel_err(a, b):
    return float(np.max(np.abs(a - b))) / max(1.0, float(np.max(np.abs(b))))


def test_gradients():
    """Analytic gradients against central finite differences."""
    rng = np.random.default_rng(1)
    env = make_env()
    for information in INFORMATION:
        for relatedness in RELATEDNESS:
            model = Model(env, [50.0, 50.0, 10.0, 10.0], [3.0, 2.0, 4.0, 3.0], relatedness=relatedness,
                          information=information)
            worst_u, worst_v, worst_phi = 0.0, 0.0, 0.0
            for _ in range(2):
                P, hist = random_setup(rng)
                model.set_history(hist)
                for i in range(model.n):
                    D = model.grad_utilities(P, i)
                    for j in range(model.n):
                        worst_u = max(worst_u, rel_err(D[j], fd_grad(lambda Q, j=j: model.utilities(Q)[j], P, i)))
                    worst_v = max(worst_v, rel_err(model.grad_value(P, i), fd_grad(lambda Q: model.value(Q, i), P, i)))
                    worst_phi = max(worst_phi, rel_err(model.grad_potential(P, i), fd_grad(model.potential, P, i)))
            report(f"gradient of u_j with respect to P_i, all (i, j) [{information}, {relatedness}]", worst_u, 1e-6)
            report(f"gradient of v_i [{information}, {relatedness}]", worst_v, 1e-6)
            report(f"gradient of Phi [{information}, {relatedness}]", worst_phi, 1e-6)
    model = Model(env, [50.0, 10.0, 10.0], 3.0, sigma_redundancy=0.2)
    P, hist = random_setup(rng, n=3)
    model.set_history(hist)
    worst = max(rel_err(model.grad_value(P, i), fd_grad(lambda Q: model.value(Q, i), P, i)) for i in range(3))
    report("gradient of v_i with a separate redundancy length scale", worst, 1e-6)


def test_potential_identity():
    """lam_i * (v_i(P') - v_i(P)) == Phi(P') - Phi(P) for unilateral changes under value-based relatedness."""
    rng = np.random.default_rng(3)
    env = make_env()
    for information in INFORMATION:
        model = Model(env, [40.0, 40.0, 15.0, 15.0], [1.0, 0.5, 2.0, 1.0], information=information)
        worst = 0.0
        for _ in range(20):
            P, hist = random_setup(rng)
            model.set_history(hist)
            i = int(rng.integers(model.n))
            P2 = P.copy()
            P2[i] += 0.1 * rng.standard_normal(P[i].shape)
            lhs = model.lam[i] * (model.value(P2, i) - model.value(P, i))
            rhs = model.potential(P2) - model.potential(P)
            worst = max(worst, abs(lhs - rhs) / max(1.0, abs(rhs)))
        report(f"weighted potential identity [{information}]", worst, 1e-10)
    # the identity must fail for the selfish game (the check has power)
    model = Model(env, [40.0, 40.0, 15.0, 15.0], 3.0, relatedness="selfish")
    P, hist = random_setup(rng)
    model.set_history(hist)
    P2 = P.copy()
    P2[0] += 0.1
    gap = abs(model.lam[0] * (model.value(P2, 0) - model.value(P, 0)) - (model.potential(P2) - model.potential(P)))
    report("identity is violated for the selfish game (expected)", 0.0 if gap > 1e-3 else 1.0, 0.5)


def test_selfish_game():
    """For beta = 0 the selfish game is an exact potential game with potential
    (team information) - (alpha / 2) * sum_k R_k - kappa * sum_k (known-hazard exposure of k).
    Selfish gradients are the same for team and marginal information."""
    rng = np.random.default_rng(11)
    env = make_env()

    def pot(model, P):
        _, red, expo, team = model.components(P)
        return team - 0.5 * model.alpha * red.sum() - model.kappa * expo.sum()

    for beta, holds in ((0.0, True), (3.0, False)):
        model = Model(env, [50.0, 50.0, 10.0, 10.0], beta, relatedness="selfish")
        worst = 0.0
        for _ in range(20):
            P, hist = random_setup(rng)
            model.set_history(hist)
            i = int(rng.integers(model.n))
            P2 = P.copy()
            P2[i] += 0.1 * rng.standard_normal(P[i].shape)
            lhs = model.utilities(P2)[i] - model.utilities(P)[i]
            worst = max(worst, abs(lhs - (pot(model, P2) - pot(model, P))) / max(1.0, abs(lhs)))
        if holds:
            report("selfish game is an exact potential game for beta = 0", worst, 1e-9)
        else:
            report("the same potential fails for beta > 0 (expected)", 0.0 if worst > 1e-3 else 1.0, 0.5)
    a = Model(env, [5.0, 5.0, 1.0, 1.0], 3.0, relatedness="selfish", information="team")
    b = Model(env, [5.0, 5.0, 1.0, 1.0], 3.0, relatedness="selfish", information="marginal")
    P, hist = random_setup(rng)
    a.set_history(hist)
    b.set_history(hist)
    gap = max(float(np.max(np.abs(a.grad_value(P, i) - b.grad_value(P, i)))) for i in range(4))
    report("selfish gradients coincide for team and marginal information", gap, 1e-9)


def test_risk_timing():
    """Coverage that a teammate provides later does not change the risk of a robot; earlier coverage does."""
    env = make_env()
    model = Model(env, [50.0, 10.0], 3.0)
    model.set_history(np.array([[-1.0, -0.8]]))
    P = np.array([[[0.40, 0.40], [0.50, 0.50]], [[0.45, 0.50], [0.50, 0.45]]])
    later = P.copy()
    later[1, 1] += 0.3                       # the last waypoint of robot 1 is never earlier than a waypoint of robot 0
    report("risk is unchanged by coverage that arrives later", abs(model.exposure(later, 0) - model.exposure(P, 0)), 1e-12)
    earlier = P.copy()
    earlier[1, 0] += 0.3
    changed = abs(model.exposure(earlier, 0) - model.exposure(P, 0))
    report("risk changes with coverage that arrives earlier (expected)", 0.0 if changed > 1e-4 else 1.0, 0.5)


def test_projection():
    rng = np.random.default_rng(4)
    worst_feas, worst_opt, worst_idem = 0.0, 0.0, 0.0
    for _ in range(40):
        x0 = rng.uniform(LO, HI)
        P = x0 + 0.5 * rng.standard_normal((3, 2))
        Y = project(P, x0, LO, HI, DMAX)
        prev = np.vstack([x0[None], Y[:-1]])
        viol = max(0.0, float(np.max(np.linalg.norm(Y - prev, axis=1) - DMAX)),
                   float(np.max(LO - Y)), float(np.max(Y - HI)))
        worst_feas = max(worst_feas, viol)
        worst_idem = max(worst_idem, float(np.max(np.abs(project(Y, x0, LO, HI, DMAX) - Y))))
        cons = [{"type": "ineq", "fun": lambda z: DMAX ** 2 - np.sum((z[:2] - x0) ** 2)}]
        for t in (1, 2):
            cons.append({"type": "ineq",
                         "fun": lambda z, t=t: DMAX ** 2 - np.sum((z[2 * t:2 * t + 2] - z[2 * t - 2:2 * t]) ** 2)})
        ref = minimize(lambda z: np.sum((z - P.ravel()) ** 2), np.tile(x0, 3), method="SLSQP",
                       jac=lambda z: 2 * (z - P.ravel()), bounds=[(LO[0], HI[0]), (LO[1], HI[1])] * 3,
                       constraints=cons, options={"ftol": 1e-14, "maxiter": 500})
        worst_opt = max(worst_opt, float(np.sum((Y - P) ** 2) - ref.fun))
    report("projection feasibility (largest constraint violation)", worst_feas, 1e-8)
    report("projection idempotence", worst_idem, 1e-8)
    report("projection is at least as close as a reference solver (excess squared distance)", worst_opt, 1e-7)


def test_planner():
    """Phi never decreases over sweeps or centralized iterations, and the plans stay feasible."""
    rng = np.random.default_rng(5)
    env = make_env()
    model = Model(env, [50.0, 50.0, 10.0, 10.0], 3.0)
    model.set_history(X0)
    drop_seq, drop_cen, feasible = 0.0, 0.0, True
    for _ in range(3):
        P0 = np.stack([project(X0[i] + 0.2 * rng.standard_normal((3, 2)), X0[i], LO, HI, DMAX) for i in range(4)])
        P, log = solve(model, P0, X0, LO, HI, DMAX)
        drop_seq = max(drop_seq, float(np.max(-np.diff(log["phi"]))))
        Pc, logc = solve_centralized(model, P0, X0, LO, HI, DMAX)
        drop_cen = max(drop_cen, float(np.max(-np.diff(logc["phi"]))) if len(logc["phi"]) > 1 else 0.0)
        feasible = feasible and all(is_feasible(Q[i], X0[i], LO, HI, DMAX, tol=1e-8) for Q in (P, Pc) for i in range(4))
    report("Phi is nondecreasing over sequential sweeps (largest decrease)", max(drop_seq, 0.0), 1e-9)
    report("Phi is nondecreasing over centralized iterations (largest decrease)", max(drop_cen, 0.0), 1e-9)
    report("solved plans are feasible", 0.0 if feasible else 1.0, 0.5)


if __name__ == "__main__":
    test_gradients()
    test_potential_identity()
    test_selfish_game()
    test_risk_timing()
    test_projection()
    test_planner()
    print(f"\n{'ALL CHECKS PASSED' if not FAILS else 'FAILED: ' + '; '.join(FAILS)}")
    sys.exit(1 if FAILS else 0)
