from __future__ import annotations

import numpy as np

from .config import GeometryConfig
from .mesh import Mesh


def spiral_groove_mask(mesh: Mesh, geom: GeometryConfig) -> np.ndarray:
    alpha = np.deg2rad(geom.spiral_angle_deg)
    tan_alpha = np.tan(alpha)
    if abs(tan_alpha) < 1.0e-12:
        tan_alpha = np.copysign(1.0e-12, tan_alpha if tan_alpha != 0.0 else 1.0)
    theta_c = np.log(np.maximum(mesh.R, 1.0e-12) / geom.rg) / tan_alpha
    phi = np.mod(mesh.TH - theta_c, geom.theta_period)
    return (mesh.R >= geom.rg) & (phi < geom.groove_width_ratio * geom.theta_period)


def film_thickness(mesh: Mesh, geom: GeometryConfig) -> tuple[np.ndarray, np.ndarray]:
    mask = spiral_groove_mask(mesh, geom)
    h = geom.h0 + geom.hg * mask.astype(float)
    return h, mask

