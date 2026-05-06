from __future__ import annotations

import numpy as np

from .config import OperatingConfig
from .mesh import Mesh


def pressure_gradient(mesh: Mesh, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    dpdr = np.empty_like(p)
    dpdr[1:-1, :] = (p[2:, :] - p[:-2, :]) / (2.0 * mesh.dr)
    dpdr[0, :] = (p[1, :] - p[0, :]) / mesh.dr
    dpdr[-1, :] = (p[-1, :] - p[-2, :]) / mesh.dr
    dpdt = (np.roll(p, -1, axis=1) - np.roll(p, 1, axis=1)) / (2.0 * mesh.dtheta)
    return dpdr, dpdt


def average_velocity(mesh: Mesh, p: np.ndarray, h: np.ndarray, props: dict, operating: OperatingConfig) -> dict:
    mu = props["mu"]
    dpdr, dpdt = pressure_gradient(mesh, p)
    ur = -(h**2 / (12.0 * mu)) * dpdr
    ut = -(h**2 / (12.0 * mu * mesh.R)) * dpdt + 0.5 * operating.omega * mesh.R
    return {"ur": ur, "ut": ut, "dpdr": dpdr, "dpdt": dpdt}

