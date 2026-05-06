from __future__ import annotations

from functools import lru_cache

import numpy as np

try:
    from CoolProp.CoolProp import PropsSI
except Exception:  # pragma: no cover - optional dependency
    PropsSI = None


def _ideal_co2(p: np.ndarray, T: np.ndarray) -> dict[str, np.ndarray]:
    rho = p / (188.9241 * T)
    mu = 1.48e-5 * np.maximum(T / 293.15, 0.2) ** 0.72
    k = 0.0166 * np.maximum(T / 293.15, 0.2) ** 0.85
    return {
        "rho": np.clip(rho, 0.01, 1200.0),
        "mu": np.clip(mu, 8.0e-6, 8.0e-5),
        "cp": np.full_like(rho, 1100.0),
        "k": np.clip(k, 0.008, 0.12),
        "backend": np.full(rho.shape, "ideal_fallback", dtype=object),
    }


@lru_cache(maxsize=32)
def _isothermal_table(T_value: float, n: int = 320):
    p_min = 1.0e5
    p_max = 8.0e7
    p_grid = np.linspace(p_min, p_max, n)
    T_grid = np.full_like(p_grid, T_value)
    try:
        rho = np.asarray(PropsSI("D", "P", p_grid, "T", T_grid, "CO2"), dtype=float)
        mu = np.asarray(PropsSI("V", "P", p_grid, "T", T_grid, "CO2"), dtype=float)
        cp = np.asarray(PropsSI("C", "P", p_grid, "T", T_grid, "CO2"), dtype=float)
        k = np.asarray(PropsSI("L", "P", p_grid, "T", T_grid, "CO2"), dtype=float)
    except Exception:
        fallback = _ideal_co2(p_grid, T_grid)
        rho, mu, cp, k = fallback["rho"], fallback["mu"], fallback["cp"], fallback["k"]
    return p_grid, rho, mu, cp, k


def _interp_isothermal_props(p: np.ndarray, T: np.ndarray) -> dict[str, np.ndarray] | None:
    if float(np.ptp(T)) > 1.0e-9:
        return None
    T_key = round(float(T.flat[0]), 6)
    p_grid, rho_g, mu_g, cp_g, k_g = _isothermal_table(T_key)
    return {
        "rho": np.interp(p, p_grid, rho_g),
        "mu": np.interp(p, p_grid, mu_g),
        "cp": np.interp(p, p_grid, cp_g),
        "k": np.interp(p, p_grid, k_g),
        "backend": np.full(p.shape, "CoolProp_table", dtype=object),
    }


def _propssi_grid(output: str, p: np.ndarray, T: np.ndarray) -> np.ndarray:
    try:
        return np.asarray(PropsSI(output, "P", p, "T", T, "CO2"), dtype=float)
    except Exception:
        out = np.empty(p.size, dtype=float)
        fp = p.ravel()
        ft = T.ravel()
        for i, (pi, ti) in enumerate(zip(fp, ft)):
            out[i] = PropsSI(output, "P", float(pi), "T", float(ti), "CO2")
        return out.reshape(p.shape)


def co2_props(p, T) -> dict[str, np.ndarray]:
    p_arr = np.asarray(p, dtype=float)
    T_arr = np.asarray(T, dtype=float)
    p_safe = np.clip(p_arr, 1.0e5, 8.0e7)
    T_safe = np.clip(T_arr, 220.0, 2000.0)

    if PropsSI is None:
        return _ideal_co2(p_safe, T_safe)

    if float(np.ptp(T_safe)) > 1.0e-8:
        return _ideal_co2(p_safe, T_safe)

    try:
        table_props = _interp_isothermal_props(p_safe, T_safe)
        if table_props is not None:
            rho = table_props["rho"]
            mu = table_props["mu"]
            cp = table_props["cp"]
            k = table_props["k"]
            backend = "CoolProp_table"
        else:
            rho = _propssi_grid("D", p_safe, T_safe)
            mu = _propssi_grid("V", p_safe, T_safe)
            cp = _propssi_grid("C", p_safe, T_safe)
            k = _propssi_grid("L", p_safe, T_safe)
            backend = "CoolProp"
    except Exception:
        return _ideal_co2(p_safe, T_safe)

    return {
        "rho": np.clip(rho, 0.01, 1200.0),
        "mu": np.clip(mu, 1.0e-7, 1.0e-3),
        "cp": np.clip(cp, 100.0, 1.0e5),
        "k": np.clip(k, 1.0e-3, 2.0),
        "backend": np.full(rho.shape, backend, dtype=object),
    }
