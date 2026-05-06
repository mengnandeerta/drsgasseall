from __future__ import annotations

import numpy as np

from .config import CaseConfig
from .geometry import film_thickness
from .mesh import make_mesh
from .performance import compute_performance, film_stiffness
from .reynolds import solve_pressure_iterative
from .thermal import solve_temperature
from .velocity import average_velocity


def _relative_error(new, old) -> float:
    return float(np.linalg.norm(new - old) / max(np.linalg.norm(old), 1.0e-30))


def solve_case(case: CaseConfig) -> dict:
    mesh = make_mesh(case.geometry, case.mesh)
    h, groove_mask = film_thickness(mesh, case.geometry)
    T = np.full((mesh.nr, mesh.nt), case.operating.T_in, dtype=float)
    p = None
    props = None
    vel = None
    pressure_info = {"pressure_history": []}
    thermal_info = {"thermal_history": [], "model": "none"}
    coupled_history = []

    for _ in range(max(1, case.solver.coupled_max_iter)):
        T_old = T.copy()
        p_old = None if p is None else p.copy()
        p, props, pressure_info = solve_pressure_iterative(mesh, h, T, case.operating, case.solver, p0=p)
        vel = average_velocity(mesh, p, h, props, case.operating)
        T_target, thermal_info = solve_temperature(mesh, p, h, props, case.operating, case.thermal)
        T = T + case.solver.relaxation_T * (T_target - T)
        err_T = _relative_error(T, T_old)
        err_p = err_T if p_old is None else _relative_error(p, p_old)
        coupled_history.append(max(err_p, err_T))
        if not case.thermal.enabled or coupled_history[-1] < case.solver.coupled_tol:
            break

    props = props if props is not None else {}
    vel = vel if vel is not None else {}
    perf = compute_performance(mesh, p, T, h, vel, props, case)
    pressure_history = pressure_info.get("pressure_history", [])
    perf["iterations"] = len(pressure_history)
    perf["coupled_iterations"] = len(coupled_history)
    perf["converged"] = bool(
        pressure_history
        and pressure_history[-1] < case.solver.pressure_tol
        and (not coupled_history or coupled_history[-1] < case.solver.coupled_tol or not case.thermal.enabled)
    )

    result = {
        "mesh": mesh,
        "h": h,
        "groove_mask": groove_mask,
        "p": p,
        "T": T,
        "props": props,
        "vel": vel,
        "performance": perf,
        "history": {
            "pressure": pressure_history,
            "coupled": coupled_history,
            "thermal": thermal_info.get("thermal_history", []),
        },
    }
    if case.performance.compute_stiffness:
        result["performance"]["stiffness_N_m"] = film_stiffness(case, solve_case)
    return result
