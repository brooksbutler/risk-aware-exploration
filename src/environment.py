"""Exploration domain: evaluation grid, hazards, and the sensing length scale."""
import numpy as np


class Environment:
    def __init__(self, xlim=(-1.5, 1.5), ylim=(-1, 1), resolution=40):
        self.xlim = xlim
        self.ylim = ylim
        self.resolution = resolution
        self.x = np.linspace(*xlim, resolution)
        self.y = np.linspace(*ylim, resolution)
        self.X, self.Y = np.meshgrid(self.x, self.y)
        self.grid_points = np.stack([self.X.ravel(), self.Y.ravel()], axis=1)
        self.hazards = []       # hazard centers
        self.sigma_r = []       # hazard standard deviations
        self.sigma_k = 0.1      # kernel length scale

    def add_hazard(self, center, sigma):
        self.hazards.append(np.array(center))
        self.sigma_r.append(sigma)
