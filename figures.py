"""Fig. 1 of the paper: trajectories of the selfish and altruistic planners in the fixed scenario.

    python figures.py <out_dir>

Fig. 2 is written by paper_tables.py (--fig).
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.model import Model
from src.simulation import run_trial


def trajectories(out_dir, lam=(50.0, 50.0, 10.0, 10.0), seed=0, **kw):
    os.makedirs(out_dir, exist_ok=True)
    colors = ["tab:blue", "tab:orange", "tab:red", "tab:green"]
    for name, relatedness in (("selfish", "selfish"), ("altruistic", "value")):
        hist, _, env = run_trial(list(lam), relatedness, seed=seed, **kw)
        probe = Model(env, lam)
        rho = probe._K(env.grid_points, hist.reshape(-1, 2), env.sigma_k ** 2).sum(1)
        mu = probe.mu(env.grid_points).reshape(env.X.shape)
        fig, ax = plt.subplots(figsize=(6.4, 4.3))
        im = ax.imshow(np.exp(-rho).reshape(env.X.shape), extent=[*env.xlim, *env.ylim], origin="lower",
                       cmap="viridis", vmin=0, vmax=1, alpha=0.8)
        ax.contour(env.X, env.Y, mu, levels=5, colors="red", linewidths=0.9, alpha=0.85)
        for i in range(hist.shape[0]):
            ax.plot(hist[i, :, 0], hist[i, :, 1], "-o", ms=2.8, color=colors[i], lw=1.0 + lam[i] / 20.0,
                    label=f"$\\lambda_{i + 1}={lam[i]:g}$")
            ax.plot(*hist[i, 0], "s", color=colors[i], ms=8, mec="k")
        ax.set_xlabel("$x$ (m)")
        ax.set_ylabel("$y$ (m)")
        ax.legend(fontsize=8, loc="upper right", ncol=2, framealpha=0.9)
        fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02, label="residual uncertainty $\\xi$")
        fig.tight_layout()
        path = os.path.join(out_dir, f"trajectories_{name}.png")
        fig.savefig(path, dpi=200, bbox_inches="tight", pad_inches=0.02)
        plt.close(fig)
        print("wrote", path)


if __name__ == "__main__":
    trajectories(sys.argv[1] if len(sys.argv) > 1 else "figures")
