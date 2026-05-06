from __future__ import annotations

from dataclasses import replace

import numpy as np

from .config import CaseConfig
from .mesh import Mesh, cell_area


def opening_force(mesh: Mesh, p: np.ndarray, case: CaseConfig) -> float:
    ref = case.operating.p_out if case.performance.force_reference_pressure == "outlet" else 0.0
    return float(np.sum((p - ref) * cell_area(mesh)) * mesh.scale_to_full)


def leakage_rate(mesh: Mesh, h: np.ndarray, rho: np.ndarray, ur: np.ndarray) -> float:
    mdot_inner = np.sum(rho[0, :] * ur[0, :] * h[0, :] * mesh.r[0] * mesh.dtheta)
    return float(abs(mdot_inner * mesh.scale_to_full))


def compute_performance(
    mesh: Mesh,
    p: np.ndarray,
    T: np.ndarray,
    h: np.ndarray,
    vel: dict,
    props: dict,
    case: CaseConfig,
) -> dict[str, float | bool | int | str | None]:
    return {
        "case_name": case.case.name,
        "converged": None,
        "iterations": None,
        "opening_force_N": opening_force(mesh, p, case),
        "leakage_rate_kg_s": leakage_rate(mesh, h, props["rho"], vel["ur"]),
        "stiffness_N_m": None,
        "T_max_K": float(np.max(T)),
        "T_out_K": float(np.mean(T[0, :])),
        "p_max_Pa": float(np.max(p)),
        "p_min_Pa": float(np.min(p)),
        "rho_mean_kg_m3": float(np.mean(props["rho"])),
        "mu_mean_Pa_s": float(np.mean(props["mu"])),
        "force_reference_pressure": case.performance.force_reference_pressure,
    }


def film_stiffness(case: CaseConfig, solve_func) -> float:
    dh = case.performance.stiffness_dh
    if dh <= 0.0 or case.geometry.h0 <= dh:
        return float("nan")
    perf_no_stiff = replace(case.performance, compute_stiffness=False)
    low = replace(case, geometry=replace(case.geometry, h0=case.geometry.h0 - dh), performance=perf_no_stiff)
    high = replace(case, geometry=replace(case.geometry, h0=case.geometry.h0 + dh), performance=perf_no_stiff)
    f_low = solve_func(low)["performance"]["opening_force_N"]
    f_high = solve_func(high)["performance"]["opening_force_N"]
    return float((f_low - f_high) / (2.0 * dh))

