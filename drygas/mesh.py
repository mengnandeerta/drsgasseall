from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import GeometryConfig, MeshConfig


@dataclass(frozen=True)
class Mesh:
    r: np.ndarray
    theta: np.ndarray
    R: np.ndarray
    TH: np.ndarray
    dr: float
    dtheta: float
    nr: int
    nt: int
    theta_period: float
    scale_to_full: float


def make_mesh(geom: GeometryConfig, mesh_cfg: MeshConfig) -> Mesh:
    theta_period = geom.theta_period if geom.use_single_groove else 2.0 * np.pi
    r = np.linspace(geom.ri, geom.ro, mesh_cfg.nr)
    theta = np.linspace(0.0, theta_period, mesh_cfg.nt, endpoint=False)
    R, TH = np.meshgrid(r, theta, indexing="ij")
    scale = geom.groove_number if geom.use_single_groove else 1.0
    return Mesh(
        r=r,
        theta=theta,
        R=R,
        TH=TH,
        dr=(geom.ro - geom.ri) / (mesh_cfg.nr - 1),
        dtheta=theta_period / mesh_cfg.nt,
        nr=mesh_cfg.nr,
        nt=mesh_cfg.nt,
        theta_period=theta_period,
        scale_to_full=scale,
    )


def cell_area(mesh: Mesh) -> np.ndarray:
    weights = np.ones(mesh.nr, dtype=float)
    weights[0] = 0.5
    weights[-1] = 0.5
    return mesh.R * (weights[:, None] * mesh.dr) * mesh.dtheta
