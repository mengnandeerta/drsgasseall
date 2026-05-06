from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


class FieldMesh:
    def __init__(self, r: np.ndarray, theta: np.ndarray):
        self.r = np.asarray(r, dtype=float)
        self.theta = np.asarray(theta, dtype=float)
        self.dtheta = float(self.theta[1] - self.theta[0]) if self.theta.size > 1 else 2.0 * np.pi
        span = float(self.theta.size * self.dtheta)
        self.theta_period = span if span > 0.0 else 2.0 * np.pi


def _expand(mesh, field):
    repeat = int(round(2.0 * np.pi / mesh.theta_period))
    if repeat <= 1:
        return mesh.theta, field
    theta = np.arange(field.shape[1] * repeat) * mesh.dtheta
    return theta, np.tile(field, (1, repeat))


def _edges(values: np.ndarray, lower: float | None = None, upper: float | None = None) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    if values.size == 1:
        step = 1.0
        return np.array([values[0] - 0.5 * step, values[0] + 0.5 * step])
    mid = 0.5 * (values[:-1] + values[1:])
    first = values[0] - (mid[0] - values[0])
    last = values[-1] + (values[-1] - mid[-1])
    edges = np.concatenate([[first], mid, [last]])
    if lower is not None:
        edges[0] = lower
    if upper is not None:
        edges[-1] = upper
    return edges


def _contour(mesh, field, title: str, cbar: str, path: Path) -> None:
    theta, values = _expand(mesh, field)
    fig, ax = plt.subplots(figsize=(7, 4))
    c = ax.contourf(theta, mesh.r, values, levels=40, cmap="viridis")
    fig.colorbar(c, ax=ax, label=cbar)
    ax.set_xlabel("theta (rad)")
    ax.set_ylabel("r (m)")
    ax.set_title(title)
    ax.set_xlim(0.0, 2.0 * np.pi)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _annulus(mesh, field, title: str, cbar: str, path: Path, cmap: str = "viridis") -> None:
    theta, values = _expand(mesh, field)
    theta_edges = _edges(theta, lower=0.0, upper=2.0 * np.pi)
    r_edges = _edges(mesh.r, lower=float(mesh.r[0]), upper=float(mesh.r[-1]))
    TH, RR = np.meshgrid(theta_edges, r_edges)
    X = RR * np.cos(TH)
    Y = RR * np.sin(TH)

    fig, ax = plt.subplots(figsize=(7, 7))
    pc = ax.pcolormesh(X, Y, values, shading="auto", cmap=cmap)
    fig.colorbar(pc, ax=ax, fraction=0.045, pad=0.03, label=cbar)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title(title)
    ax.grid(True, alpha=0.18)
    lim = float(mesh.r[-1]) * 1.05
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_annulus_fields(result: dict, output_dir: str | Path) -> None:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    mesh = result["mesh"]
    fields = [
        ("h", result["h"], "Film thickness annulus", "h (m)", "film_thickness_annulus.png"),
        ("p", result["p"], "Pressure annulus", "p (Pa)", "pressure_annulus.png"),
        ("T", result["T"], "Temperature annulus", "T (K)", "temperature_annulus.png"),
    ]
    vel = result.get("vel", {})
    if "ur" in vel:
        fields.append(("ur", vel["ur"], "Radial velocity annulus", "u_r (m/s)", "radial_velocity_annulus.png"))
    if "ut" in vel:
        fields.append(("ut", vel["ut"], "Tangential velocity annulus", "u_theta (m/s)", "tangential_velocity_annulus.png"))

    for _, values, title, cbar, filename in fields:
        _annulus(mesh, values, title, cbar, out / filename)


def plot_annulus_from_npz(fields_path: str | Path, output_dir: str | Path | None = None) -> None:
    fields_path = Path(fields_path)
    out = Path(output_dir) if output_dir is not None else fields_path.parent
    data = np.load(fields_path)
    mesh = FieldMesh(data["r"], data["theta"])
    result = {
        "mesh": mesh,
        "h": data["h"],
        "p": data["p"],
        "T": data["T"],
        "vel": {},
    }
    if "ur" in data:
        result["vel"]["ur"] = data["ur"]
    if "ut" in data:
        result["vel"]["ut"] = data["ut"]
    plot_annulus_fields(result, out)


def plot_all(result: dict, output_dir: str | Path) -> None:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    mesh = result["mesh"]
    _contour(mesh, result["h"], "Film thickness", "h (m)", out / "film_thickness_contour.png")
    _contour(mesh, result["p"], "Pressure", "p (Pa)", out / "pressure_contour.png")
    _contour(mesh, result["T"], "Temperature", "T (K)", out / "temperature_contour.png")
    plot_annulus_fields(result, out)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(mesh.r, np.mean(result["p"], axis=1))
    ax.set_xlabel("r (m)")
    ax.set_ylabel("mean p (Pa)")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "radial_pressure_average.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    hist = result["history"].get("pressure", [])
    if hist:
        ax.semilogy(range(1, len(hist) + 1), hist)
    ax.set_xlabel("iteration")
    ax.set_ylabel("pressure residual")
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "convergence.png", dpi=160)
    plt.close(fig)


def plot_sweep(csv_path: str | Path, output_dir: str | Path, x: str) -> None:
    out = Path(output_dir)
    df = pd.read_csv(csv_path)
    for y, name in [
        ("leakage_rate_kg_s", "leakage_vs_param.png"),
        ("opening_force_N", "force_vs_param.png"),
        ("stiffness_N_m", "stiffness_vs_param.png"),
    ]:
        if y not in df.columns:
            continue
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(df[x], df[y], marker="o")
        ax.set_xlabel(x)
        ax.set_ylabel(y)
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(out / name, dpi=160)
        plt.close(fig)
