"""Closed-loop metrics, computed from executed positions only and identical for every planner."""
import numpy as np

from src.model import Model

HAZARD_ZONE = 0.3     # the hazard zone is the set of grid points with mu above this level


def value_classes(lam):
    """Boolean masks (higher-valued, lower-valued). For a homogeneous team both are the whole team."""
    lam = np.asarray(lam, dtype=float)
    if np.ptp(lam) > 0:
        high = lam > lam.min()
        return high, ~high
    return np.ones(len(lam), bool), np.ones(len(lam), bool)


def hazard_exposure(hist, env, lam, beta):
    """sum_t mu(x_i(t)) * (1 + beta * xi), with xi from every position executed at earlier times."""
    probe = Model(env, lam, beta)
    s2 = env.sigma_k ** 2
    total = np.zeros(hist.shape[0])
    for t in range(1, hist.shape[1]):
        past = hist[:, :t].reshape(-1, 2)
        X = hist[:, t]
        xi = np.exp(-probe._K(X, past, s2).sum(1))
        total += probe.mu(X) * (1.0 + beta * xi)
    return total


def closed_loop_metrics(hist, lam, env, beta):
    """hist has shape (n, steps + 1, 2)."""
    lam = np.asarray(lam, dtype=float)
    n = len(lam)
    probe = Model(env, lam, beta)
    s2 = env.sigma_k ** 2
    grid = env.grid_points
    zone = probe.mu(grid) > HAZARD_ZONE
    cov = np.stack([probe._K(grid, hist[i], s2).sum(1) for i in range(n)])
    xi = np.exp(-cov.sum(0))
    high, low = value_classes(lam)
    in_zone = np.stack([probe.mu(hist[i][1:]) for i in range(n)]) > HAZARD_ZONE
    exposure = hazard_exposure(hist, env, lam, beta)
    dists, overlap = [], 0.0
    for i in range(n):
        for j in range(i + 1, n):
            dists.append(np.linalg.norm(hist[i] - hist[j], axis=1))
            overlap += probe._K(hist[i], hist[j], s2).sum()
    return {
        "unexplored": float(xi.mean()),
        "hazard_zone_unexplored": float(xi[zone].mean()),
        "safe_zone_unexplored": float(xi[~zone].mean()),
        "steps_in_hazard_zone_high": float(in_zone[high].mean()),
        "steps_in_hazard_zone_low": float(in_zone[low].mean()),
        "exposure_high": float(exposure[high].mean()),
        "exposure_low": float(exposure[low].mean()),
        "exposure_total": float(exposure.sum()),
        "value_weighted_exposure": float(lam @ exposure),
        "path_overlap": float(overlap),
        "min_pairwise_distance": float(np.array(dists).min()),
    }
