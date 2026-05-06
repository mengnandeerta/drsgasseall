from __future__ import annotations

from functools import lru_cache

import numpy as np

from .config import OperatingConfig, ThermalConfig
from .mesh import Mesh

try:
    from CoolProp.CoolProp import PropsSI
except Exception:  # pragma: no cover - optional dependency
    PropsSI = None


def initialize_temperature(mesh: Mesh, operating: OperatingConfig) -> np.ndarray:
    return np.full((mesh.nr, mesh.nt), operating.T_in, dtype=float)


@lru_cache(maxsize=64)
def _isenthalpic_temperature_table(p_in: float, T_in: float, n: int = 420):
    p_grid = np.linspace(1.0e5, max(8.0e7, p_in * 1.05), n)
    if PropsSI is None:
        exponent = 0.22
        return p_grid, T_in * np.maximum(p_grid / p_in, 1.0e-9) ** exponent
    try:
        h_in = PropsSI("H", "P", p_in, "T", T_in, "CO2")
        T_grid = np.asarray(PropsSI("T", "P", p_grid, "H", h_in, "CO2"), dtype=float)
    except Exception:
        exponent = 0.22
        T_grid = T_in * np.maximum(p_grid / p_in, 1.0e-9) ** exponent
    return p_grid, T_grid


def isenthalpic_temperature(p: np.ndarray, operating: OperatingConfig) -> np.ndarray:
    p_grid, T_grid = _isenthalpic_temperature_table(
        round(float(operating.p_in), 3),
        round(float(operating.T_in), 6),
    )
    return np.interp(np.clip(p, p_grid[0], p_grid[-1]), p_grid, T_grid)


def viscous_temperature_rise(mesh: Mesh, h: np.ndarray, props: dict, operating: OperatingConfig, coeff: float) -> np.ndarray:
    if coeff <= 0.0:
        return np.zeros_like(h)
    cp = np.maximum(props["cp"], 100.0)
    shear_speed = np.abs(operating.omega) * mesh.R
    return coeff * shear_speed * shear_speed / cp


def solve_temperature(
    mesh: Mesh,
    p: np.ndarray,
    h: np.ndarray,
    props: dict,
    operating: OperatingConfig,
    thermal: ThermalConfig,
) -> tuple[np.ndarray, dict[str, object]]:
    if not thermal.enabled or thermal.model == "none":
        return initialize_temperature(mesh, operating), {"thermal_history": [], "model": "none"}

    T_jt = isenthalpic_temperature(p, operating)
    target = operating.T_in + thermal.jt_factor * (T_jt - operating.T_in)

    if thermal.wall_temperature is not None and thermal.wall_relaxation > 0.0:
        target = target + thermal.wall_relaxation * (thermal.wall_temperature - target)

    if thermal.include_viscous_dissipation:
        target = target + viscous_temperature_rise(mesh, h, props, operating, thermal.viscous_heating_coeff)

    target[-1, :] = operating.T_in
    target = np.clip(target, thermal.Tmin, thermal.Tmax)
    return target, {
        "thermal_history": [],
        "model": thermal.model,
        "T_jt_min": float(np.min(T_jt)),
        "T_jt_out_K": float(np.mean(T_jt[0, :])),
    }
