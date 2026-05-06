from __future__ import annotations

import numpy as np
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve

from .config import OperatingConfig, SolverConfig
from .mesh import Mesh
from .properties import co2_props


def node_id(i: int, j: int, nt: int) -> int:
    return i * nt + j


def initialize_pressure(mesh: Mesh, operating: OperatingConfig) -> np.ndarray:
    frac = (mesh.r - mesh.r[0]) / (mesh.r[-1] - mesh.r[0])
    radial = operating.p_out + frac * (operating.p_in - operating.p_out)
    return np.repeat(radial[:, None], mesh.nt, axis=1)


def solve_pressure_iterative(
    mesh: Mesh,
    h: np.ndarray,
    T: np.ndarray,
    operating: OperatingConfig,
    solver: SolverConfig,
    p0: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, object]]:
    p = initialize_pressure(mesh, operating) if p0 is None else p0.copy()
    history: list[float] = []

    for _ in range(solver.pressure_max_iter):
        props = co2_props(p, T)
        rho = props["rho"]
        mu = props["mu"]
        conductance = rho * h**3 / (12.0 * mu)
        matrix, rhs = assemble_reynolds_matrix(mesh, h, rho, conductance, operating)
        solved = spsolve(matrix, rhs).reshape(mesh.nr, mesh.nt)
        p_upper = solver.max_pressure_factor * max(operating.p_in, operating.p_out)
        solved = np.clip(solved, solver.min_pressure, p_upper)
        p_new = p + solver.relaxation_p * (solved - p)
        err = relative_error(p_new, p)
        p = p_new
        history.append(float(err))
        if err < solver.pressure_tol:
            break

    props = co2_props(p, T)
    return p, props, {"pressure_history": history, "pressure_residual": history[-1] if history else None}


def assemble_reynolds_matrix(
    mesh: Mesh,
    h: np.ndarray,
    rho: np.ndarray,
    conductance: np.ndarray,
    operating: OperatingConfig,
):
    n = mesh.nr * mesh.nt
    A = lil_matrix((n, n), dtype=float)
    b = np.zeros(n, dtype=float)
    dr2 = mesh.dr * mesh.dr
    dt2 = mesh.dtheta * mesh.dtheta

    for i in range(mesh.nr):
        for j in range(mesh.nt):
            row = node_id(i, j, mesh.nt)
            if i == 0:
                A[row, row] = 1.0
                b[row] = operating.p_out
                continue
            if i == mesh.nr - 1:
                A[row, row] = 1.0
                b[row] = operating.p_in
                continue

            jp = (j + 1) % mesh.nt
            jm = (j - 1) % mesh.nt
            ip = i + 1
            im = i - 1
            r = mesh.r[i]
            ae = 0.5 * (conductance[ip, j] + conductance[i, j]) * (r + 0.5 * mesh.dr) / (r * dr2)
            aw = 0.5 * (conductance[im, j] + conductance[i, j]) * (r - 0.5 * mesh.dr) / (r * dr2)
            an = 0.5 * (conductance[i, jp] + conductance[i, j]) / (r * r * dt2)
            as_ = 0.5 * (conductance[i, jm] + conductance[i, j]) / (r * r * dt2)
            A[row, node_id(ip, j, mesh.nt)] = ae
            A[row, node_id(im, j, mesh.nt)] = aw
            A[row, node_id(i, jp, mesh.nt)] = an
            A[row, node_id(i, jm, mesh.nt)] = as_
            A[row, row] = -(ae + aw + an + as_)
            d_rho_h_dtheta = (rho[i, jp] * h[i, jp] - rho[i, jm] * h[i, jm]) / (2.0 * mesh.dtheta)
            b[row] = 0.5 * operating.omega * d_rho_h_dtheta

    return A.tocsr(), b


def relative_error(new: np.ndarray, old: np.ndarray) -> float:
    return float(np.linalg.norm(new - old) / max(np.linalg.norm(old), 1.0e-30))

