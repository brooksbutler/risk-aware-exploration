"""Sequential projected-gradient best-response planner, plus a centralized baseline.

* project(): exact Euclidean projection onto the waypoint set
  {box} intersect {|P[0] - x0| <= dmax} intersect {|P[t] - P[t-1]| <= dmax},
  computed with Dykstra's alternating projections.
* best_response(): projected gradient ascent on v_i with Armijo backtracking
  along the projection arc, so v_i never decreases. The trial step is scale
  free: it moves the fastest waypoint by at most dmax before projection.
* solve(): Gauss-Seidel sweeps. Agent i always uses the most recent plans of
  the agents that updated before it in the same sweep.
* solve_centralized(): joint projected gradient ascent on the potential Phi.
"""
import math

import numpy as np


def is_feasible(P, x0, lo, hi, dmax, tol=1e-9):
    if np.any(P < lo - tol) or np.any(P > hi + tol):
        return False
    prev = np.vstack([x0[None, :], P[:-1]])
    return bool(np.all(np.linalg.norm(P - prev, axis=1) <= dmax + tol))


def project(P, x0, lo, hi, dmax, max_iter=5000, tol=1e-10):
    """Dykstra's algorithm over {box} and the m step-length sets (scalar arithmetic for speed)."""
    if is_feasible(P, x0, lo, hi, dmax, tol=0.0):
        return P.copy()
    m = len(P)
    y = [[float(P[t][0]), float(P[t][1])] for t in range(m)]
    x0x, x0y = float(x0[0]), float(x0[1])
    lox, loy, hix, hiy = float(lo[0]), float(lo[1]), float(hi[0]), float(hi[1])
    inc_box = [[0.0, 0.0] for _ in range(m)]
    inc = [[0.0, 0.0, 0.0, 0.0] for _ in range(m)]   # per step set: increments of (y[t-1], y[t])
    for _ in range(max_iter):
        delta = 0.0
        for t in range(m):                             # box
            zx, zy = y[t][0] + inc_box[t][0], y[t][1] + inc_box[t][1]
            nx, ny = min(max(zx, lox), hix), min(max(zy, loy), hiy)
            inc_box[t][0], inc_box[t][1] = zx - nx, zy - ny
            delta = max(delta, abs(nx - y[t][0]), abs(ny - y[t][1]))
            y[t][0], y[t][1] = nx, ny
        # first step: ball around the fixed current position
        zx, zy = y[0][0] + inc[0][2], y[0][1] + inc[0][3]
        dx, dy = zx - x0x, zy - x0y
        nd = math.hypot(dx, dy)
        if nd > dmax:
            nx, ny = x0x + dx * dmax / nd, x0y + dy * dmax / nd
        else:
            nx, ny = zx, zy
        inc[0][2], inc[0][3] = zx - nx, zy - ny
        delta = max(delta, abs(nx - y[0][0]), abs(ny - y[0][1]))
        y[0][0], y[0][1] = nx, ny
        for t in range(1, m):                          # |y[t] - y[t-1]| <= dmax
            px, py = y[t - 1][0] + inc[t][0], y[t - 1][1] + inc[t][1]
            qx, qy = y[t][0] + inc[t][2], y[t][1] + inc[t][3]
            dx, dy = qx - px, qy - py
            nd = math.hypot(dx, dy)
            if nd > dmax:
                c = 0.5 * (nd - dmax) / nd
                npx, npy, nqx, nqy = px + c * dx, py + c * dy, qx - c * dx, qy - c * dy
            else:
                npx, npy, nqx, nqy = px, py, qx, qy
            inc[t][0], inc[t][1], inc[t][2], inc[t][3] = px - npx, py - npy, qx - nqx, qy - nqy
            delta = max(delta, abs(npx - y[t - 1][0]), abs(npy - y[t - 1][1]),
                        abs(nqx - y[t][0]), abs(nqy - y[t][1]))
            y[t - 1][0], y[t - 1][1], y[t][0], y[t][1] = npx, npy, nqx, nqy
        if delta < tol:
            break
    return np.array(y)


def _gmax(g):
    return float(np.max(np.linalg.norm(g.reshape(-1, 2), axis=1)))


def _step_cap(g, dmax, g_ref):
    """Largest trial step: moves the fastest waypoint by at most dmax, and is
    bounded by 10 * dmax / g_ref when the gradient is small (g_ref is the
    gradient scale at the start of the planning round)."""
    return dmax / max(_gmax(g), 0.1 * g_ref)


def gradient_scales(model, P):
    """Per-agent gradient scale of v_i at the initial plans of a planning round."""
    s = np.array([_gmax(model.grad_value(P, i)) for i in range(model.n)])
    return np.maximum(s, 1e-2 * max(float(s.mean()), 1e-300))


def best_response(model, P, X0, i, lo, hi, dmax, g_ref, max_inner=30, res_tol=1e-4, armijo=1e-4):
    """In-place update of P[i] by projected gradient ascent on v_i.

    Trial step: the Barzilai-Borwein (spectral) estimate from the last two
    iterates, clipped to (0, cap]; the first trial is cap (see _step_cap). The
    step is then halved until the Armijo condition along the projection arc
    holds, so v_i never decreases. The loop stops when the projected-gradient
    residual |Proj(P_i + (dmax / g_ref) * g) - P_i| falls below res_tol; this
    residual is zero exactly at a first-order best response and is measured in
    units of distance. Returns the number of gradient evaluations."""
    n_grad = 0
    Pi_old = g_old = None
    s_ref = dmax / g_ref
    for _ in range(max_inner):
        Pi = P[i].copy()
        val = model.value(P, i)
        g = model.grad_value(P, i)
        n_grad += 1
        if np.max(np.abs(project(Pi + s_ref * g, X0[i], lo, hi, dmax) - Pi)) < res_tol:
            break
        cap = _step_cap(g, dmax, g_ref)
        full = project(Pi + cap * g, X0[i], lo, hi, dmax)
        eta = cap
        if Pi_old is not None:
            s, y = Pi - Pi_old, g - g_old
            curv = -float(np.sum(s * y))
            if curv > 0.0:
                eta = min(cap, max(float(np.sum(s * s)) / curv, 1e-6 * cap))
        accepted = False
        for _bt in range(40):
            cand = full if eta == cap else project(Pi + eta * g, X0[i], lo, hi, dmax)
            P[i] = cand
            if model.value(P, i) >= val + armijo * float(np.sum(g * (cand - Pi))):
                accepted = True
                break
            eta *= 0.5
        if not accepted:
            P[i] = Pi
            break
        Pi_old, g_old = Pi, g
    return n_grad


def stationarity_residual(model, P, X0, lo, hi, dmax, g_ref):
    """max_i |Proj(P_i + (dmax / g_ref_i) * grad_i v_i) - P_i|.
    Zero exactly at a first-order SNE; units of distance."""
    res = 0.0
    for i in range(model.n):
        g = model.grad_value(P, i)
        q = project(P[i] + (dmax / g_ref[i]) * g, X0[i], lo, hi, dmax)
        res = max(res, float(np.max(np.abs(q - P[i]))))
    return res


def solve(model, P, X0, lo, hi, dmax, max_sweeps=8, sweep_tol=1e-4, **br_kwargs):
    """Sequential best-response sweeps. Returns (P, log)."""
    P = P.copy()
    phi = [model.potential(P)]
    g_ref = gradient_scales(model, P)
    n_grad = model.n
    sweeps = 0
    for _ in range(max_sweeps):
        P_before = P.copy()
        for i in range(model.n):
            n_grad += best_response(model, P, X0, i, lo, hi, dmax, g_ref[i], **br_kwargs)
        sweeps += 1
        phi.append(model.potential(P))
        if np.max(np.abs(P - P_before)) < sweep_tol:
            break
    log = {"phi": phi, "sweeps": sweeps, "n_grad": n_grad,
           "residual": stationarity_residual(model, P, X0, lo, hi, dmax, g_ref)}
    return P, log


def solve_centralized(model, P, X0, lo, hi, dmax, max_iter=240, res_tol=1e-4, armijo=1e-4):
    """Joint projected gradient ascent on Phi over all agents' plans (same step rule)."""
    P = P.copy()
    n = model.n
    phi = [model.potential(P)]
    n_grad = 0
    P_old = G_old = None
    proj = lambda Q: np.stack([project(Q[i], X0[i], lo, hi, dmax) for i in range(n)])
    g_ref_v = gradient_scales(model, P)          # per-agent gradient scales of v_i at the initial plans
    # Block scaling: the gradient of Phi in block i is lam_i * grad v_i, so with heterogeneous
    # values a single step size is badly scaled. Each block is divided by lam_i * g_ref_i, which
    # makes the search direction the per-agent normalized gradient of v_i. Blockwise positive
    # scaling keeps it an ascent direction for Phi, and the Armijo test uses the true gradient.
    scale = (model.lam * g_ref_v)[:, None, None]
    for _ in range(max_iter):
        G = np.stack([model.grad_potential(P, i) for i in range(n)])
        n_grad += n
        E = G / scale
        if np.max(np.abs(proj(P + dmax * E) - P)) < res_tol:
            break
        cap = dmax / max(_gmax(E), 0.1)
        full = proj(P + cap * E)
        eta = cap
        if P_old is not None:
            s, y = P - P_old, E - G_old
            curv = -float(np.sum(s * y))
            if curv > 0.0:
                eta = min(cap, max(float(np.sum(s * s)) / curv, 1e-6 * cap))
        accepted = False
        for _bt in range(40):
            C = full if eta == cap else proj(P + eta * E)
            v = model.potential(C)
            if v >= phi[-1] + armijo * float(np.sum(G * (C - P))):
                accepted = True
                break
            eta *= 0.5
        if not accepted:
            break
        P_old, G_old = P, E
        P = C
        phi.append(v)
    log = {"phi": phi, "sweeps": len(phi) - 1, "n_grad": n_grad,
           "residual": stationarity_residual(model, P, X0, lo, hi, dmax, g_ref_v)}
    return P, log
