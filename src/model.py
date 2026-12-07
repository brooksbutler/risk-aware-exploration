"""Utilities of the risk-aware exploration game and their gradients.

Every quantity the planner optimizes is defined here once, as a utility, and
each gradient below is the derivative of that utility. tests/test_model.py
checks every gradient against finite differences.

Conventions
-----------
* n robots. P has shape (n, T, 2): the T planned waypoints of each robot. The
  current position of a robot is fixed and already part of the history, so it
  is not a decision variable.
* hist is an (H, 2) array of every position executed so far by any robot.
* rho(q) = sum_h K(q, h) + sum_j sum_t K(q, P[j, t])     coverage density
  xi(q)  = exp(-rho(q))                                   residual uncertainty
* Private utility of robot j:

      u_j = I - alpha * R_j - kappa * sum_s p_j(s)

  I     information of the team: the reduction of sum_q xi(q) achieved by all
        planned trajectories. It is the same for every robot.
        (information="marginal" credits robot j with its own marginal
        contribution to that reduction instead; used as an ablation.)
  R_j   redundancy: sum over k != j and all waypoint pairs of K_R(P[j,s], P[k,r]).
  p_j(s) = mu(P[j,s]) * (1 + beta_j * xi_j^s(P[j,s]))    risk intensity, where mu
        is the known hazard field and xi_j^s is the uncertainty that robot j
        meets on arrival at waypoint s: it counts the history and the waypoints
        that teammates plan to visit strictly earlier (r < s).
  kappa risk weight, common to all robots. The robot values lam do not enter
        the private utilities.

* Altruistic utility v_i = sum_j Gamma[i, j] * u_j with relatedness
  Gamma[i, j] = lam_j / lam_i ("value"), the identity ("selfish"), or all ones
  ("equal"). The weighted social welfare is Phi = sum_j lam_j * u_j.
"""
import numpy as np


def relatedness_matrix(lam, mode):
    lam = np.asarray(lam, dtype=float)
    n = len(lam)
    if mode == "value":      # gamma_ij = lam_j / lam_i
        return lam[None, :] / lam[:, None]
    if mode == "selfish":    # Gamma = I
        return np.eye(n)
    if mode == "equal":      # Gamma = all ones
        return np.ones((n, n))
    raise ValueError(mode)


class Model:
    def __init__(self, env, lam, beta=3.0, alpha=10.0, kappa=20.0, relatedness="value",
                 information="team", sigma_redundancy=None):
        assert information in ("team", "marginal")
        self.grid = env.grid_points
        self.s2 = float(env.sigma_k) ** 2
        self.s2R = float(sigma_redundancy if sigma_redundancy is not None else env.sigma_k) ** 2
        self.haz = np.array(env.hazards, dtype=float).reshape(-1, 2)
        self.haz_s2 = np.array(env.sigma_r, dtype=float) ** 2
        self.lam = np.asarray(lam, dtype=float)
        self.beta = np.asarray(beta, dtype=float) * np.ones_like(self.lam)
        self.n = len(self.lam)
        self.alpha = float(alpha)
        self.kappa = float(kappa)
        self.information = information
        self.relatedness = relatedness
        self.Gamma = relatedness_matrix(self.lam, relatedness)
        self.set_history(np.zeros((0, 2)))

    # ---------------- kernels ----------------
    @staticmethod
    def _K(A, B, s2):
        d2 = ((A[:, None, :] - B[None, :, :]) ** 2).sum(-1)
        return np.exp(-d2 / (2.0 * s2))

    @staticmethod
    def _gradK_first(A, B, Kab, s2):
        """sum_b grad_a K(a, b), given Kab = K(A, B). Returns (len(A), 2)."""
        return np.einsum("ab,abc->ac", Kab, B[None, :, :] - A[:, None, :]) / s2

    def mu(self, X):
        if len(self.haz) == 0:
            return np.zeros(len(X))
        d2 = ((X[:, None, :] - self.haz[None, :, :]) ** 2).sum(-1)
        return np.exp(-d2 / (2.0 * self.haz_s2[None, :])).sum(1)

    def grad_mu(self, X):
        if len(self.haz) == 0:
            return np.zeros_like(X)
        d = X[:, None, :] - self.haz[None, :, :]
        w = np.exp(-(d ** 2).sum(-1) / (2.0 * self.haz_s2[None, :]))
        return -(w[:, :, None] * d / self.haz_s2[None, :, None]).sum(1)

    # ---------------- state ----------------
    def set_history(self, hist):
        self.hist = np.asarray(hist, dtype=float).reshape(-1, 2)
        if len(self.hist):
            self.rho_hist = self._K(self.grid, self.hist, self.s2).sum(1)
        else:
            self.rho_hist = np.zeros(len(self.grid))

    def _fields(self, P):
        Kg = [self._K(self.grid, P[j], self.s2) for j in range(self.n)]   # (Q, T) each
        rp = np.stack([k.sum(1) for k in Kg])                             # (n, Q)
        rho = self.rho_hist + rp.sum(0)
        return Kg, rp, rho

    @staticmethod
    def _earlier(m_s, m_r):
        """M[s, r] = 1 if a teammate's waypoint r is visited before waypoint s is reached."""
        return (np.arange(m_r)[None, :] < np.arange(m_s)[:, None]).astype(float)

    def _arrival_rho(self, P, j):
        """Coverage density that robot j meets on arrival at each of its planned waypoints."""
        rr = self._K(P[j], self.hist, self.s2).sum(1) if len(self.hist) else np.zeros(len(P[j]))
        for k in range(self.n):
            if k != j:
                rr = rr + (self._K(P[j], P[k], self.s2) * self._earlier(len(P[j]), len(P[k]))).sum(1)
        return rr

    def exposure(self, P, j):
        """Planned hazard exposure of robot j: sum_s mu * (1 + beta_j * xi on arrival)."""
        rr = self._arrival_rho(P, j)
        return float(np.sum(self.mu(P[j]) * (1.0 + self.beta[j] * np.exp(-rr))))

    # ---------------- utilities ----------------
    def components(self, P):
        """(information_j, redundancy_j, exposure_j, team information), with
        u_j = information_j - alpha * redundancy_j - kappa * exposure_j."""
        _, rp, rho = self._fields(P)
        team = float(np.sum(np.exp(-self.rho_hist) - np.exp(-rho)))
        info, red, expo = np.zeros(self.n), np.zeros(self.n), np.zeros(self.n)
        for j in range(self.n):
            if self.information == "team":
                info[j] = team
            else:
                rho_mj = rho - rp[j]
                info[j] = np.sum(np.exp(-rho_mj) * (1.0 - np.exp(-rp[j])))
            red[j] = sum(self._K(P[j], P[k], self.s2R).sum() for k in range(self.n) if k != j)
            expo[j] = self.exposure(P, j)
        return info, red, expo, team

    def utilities(self, P):
        info, red, expo, _ = self.components(P)
        return info - self.alpha * red - self.kappa * expo

    def value(self, P, i):
        return float(self.Gamma[i] @ self.utilities(P))

    def potential(self, P):
        return float(self.lam @ self.utilities(P))

    # ---------------- gradients ----------------
    def grad_utilities(self, P, i):
        """D[j] = d u_j / d P[i], shape (n, T, 2)."""
        Kg, rp, rho = self._fields(P)
        xi = np.exp(-rho)
        Pi = P[i]
        dKg = Kg[i][:, :, None] * (self.grid[:, None, :] - Pi[None, :, :]) / self.s2   # (Q, T, 2)
        D = np.zeros((self.n,) + Pi.shape)
        for j in range(self.n):
            # ---- information ----
            if self.information == "team" or j == i:
                wq = xi
            else:
                wq = -(np.exp(-(rho - rp[j])) - xi)
            g_info = np.einsum("q,qmc->mc", wq, dKg)
            # ---- redundancy ----
            if j == i:
                g_red = np.zeros_like(Pi)
                for k in range(self.n):
                    if k != i:
                        g_red += self._gradK_first(Pi, P[k], self._K(Pi, P[k], self.s2R), self.s2R)
            else:
                g_red = self._gradK_first(Pi, P[j], self._K(Pi, P[j], self.s2R), self.s2R)
            # ---- risk ----
            if j == i:
                xi_i = np.exp(-self._arrival_rho(P, i))
                g_rho = np.zeros_like(Pi)
                if len(self.hist):
                    g_rho += self._gradK_first(Pi, self.hist, self._K(Pi, self.hist, self.s2), self.s2)
                for k in range(self.n):
                    if k != i:
                        Kik = self._K(Pi, P[k], self.s2) * self._earlier(len(Pi), len(P[k]))
                        g_rho += self._gradK_first(Pi, P[k], Kik, self.s2)
                mu_i = self.mu(Pi)
                g_risk = self.kappa * (self.grad_mu(Pi) * (1.0 + self.beta[i] * xi_i)[:, None]
                                       - self.beta[i] * (mu_i * xi_i)[:, None] * g_rho)
            else:
                w_j = np.exp(-self._arrival_rho(P, j)) * self.mu(P[j])                # (T_j,)
                Kij = self._K(Pi, P[j], self.s2) * self._earlier(len(P[j]), len(Pi)).T
                g = np.einsum("ab,b,abc->ac", Kij, w_j, P[j][None, :, :] - Pi[:, None, :]) / self.s2
                g_risk = -self.kappa * self.beta[j] * g
            D[j] = g_info - self.alpha * g_red - g_risk
        return D

    def grad_value(self, P, i):
        return np.einsum("j,jmc->mc", self.Gamma[i], self.grad_utilities(P, i))

    def grad_potential(self, P, i):
        return np.einsum("j,jmc->mc", self.lam, self.grad_utilities(P, i))
