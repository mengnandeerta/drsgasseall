from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class CaseInfo:
    name: str
    description: str = ""
    model_level: str = "isothermal_reynolds"


@dataclass(frozen=True)
class FluidConfig:
    name: str = "CO2"
    property_model: str = "CoolProp"


@dataclass(frozen=True)
class OperatingConfig:
    p_in: float
    p_out: float
    T_in: float
    speed_rpm: float
    rotation_direction: int = 1

    @property
    def omega(self) -> float:
        import math

        return self.rotation_direction * 2.0 * math.pi * self.speed_rpm / 60.0


@dataclass(frozen=True)
class GeometryConfig:
    ri: float
    ro: float
    rg: float
    h0: float
    hg: float
    groove_number: int
    spiral_angle_deg: float
    groove_width_ratio: float = 0.5
    use_single_groove: bool = True

    @property
    def theta_period(self) -> float:
        import math

        return 2.0 * math.pi / self.groove_number


@dataclass(frozen=True)
class MeshConfig:
    nr: int = 80
    nt: int = 60


@dataclass(frozen=True)
class SolverConfig:
    pressure_max_iter: int = 100
    pressure_tol: float = 1.0e-6
    coupled_max_iter: int = 8
    coupled_tol: float = 1.0e-4
    property_max_iter: int = 100
    property_tol: float = 1.0e-5
    relaxation_p: float = 0.35
    relaxation_T: float = 0.45
    min_pressure: float = 1.0e5
    max_pressure_factor: float = 3.0


@dataclass(frozen=True)
class ThermalConfig:
    enabled: bool = False
    model: str = "none"
    wall_temperature: float | None = None
    include_viscous_dissipation: bool = False
    jt_factor: float = 1.0
    wall_relaxation: float = 0.0
    viscous_heating_coeff: float = 0.0
    Tmin: float = 220.0
    Tmax: float = 1200.0


@dataclass(frozen=True)
class PerformanceConfig:
    force_reference_pressure: str = "outlet"
    stiffness_dh: float = 0.1e-6
    compute_stiffness: bool = True


@dataclass(frozen=True)
class OutputConfig:
    dir: str = "results/case"
    save_fields: bool = True
    save_plots: bool = True


@dataclass(frozen=True)
class CaseConfig:
    case: CaseInfo
    fluid: FluidConfig
    operating: OperatingConfig
    geometry: GeometryConfig
    mesh: MeshConfig
    solver: SolverConfig
    thermal: ThermalConfig
    performance: PerformanceConfig
    output: OutputConfig
    source_path: Path | None = None


def _section(data: dict[str, Any], key: str) -> dict[str, Any]:
    value = data.get(key, {})
    if not isinstance(value, dict):
        raise ValueError(f"Section {key!r} must be a mapping.")
    return value


def load_case(path: str | Path) -> CaseConfig:
    source = Path(path).resolve()
    data = yaml.safe_load(source.read_text(encoding="utf-8")) or {}

    case = _section(data, "case")
    fluid = _section(data, "fluid")
    operating = _section(data, "operating")
    geometry = _section(data, "geometry")
    mesh = _section(data, "mesh")
    solver = _section(data, "solver")
    thermal = _section(data, "thermal")
    performance = _section(data, "performance")
    output = _section(data, "output")

    cfg = CaseConfig(
        case=CaseInfo(
            name=str(case["name"]),
            description=str(case.get("description", "")),
            model_level=str(case.get("model_level", "isothermal_reynolds")),
        ),
        fluid=FluidConfig(
            name=str(fluid.get("name", "CO2")),
            property_model=str(fluid.get("property_model", fluid.get("property_backend", "CoolProp"))),
        ),
        operating=OperatingConfig(
            p_in=float(operating["p_in"]),
            p_out=float(operating["p_out"]),
            T_in=float(operating["T_in"]),
            speed_rpm=float(operating["speed_rpm"]),
            rotation_direction=int(operating.get("rotation_direction", 1)),
        ),
        geometry=GeometryConfig(
            ri=float(geometry["ri"]),
            ro=float(geometry["ro"]),
            rg=float(geometry["rg"]),
            h0=float(geometry["h0"]),
            hg=float(geometry["hg"]),
            groove_number=int(geometry["groove_number"]),
            spiral_angle_deg=float(geometry["spiral_angle_deg"]),
            groove_width_ratio=float(geometry.get("groove_width_ratio", 0.5)),
            use_single_groove=bool(geometry.get("use_single_groove", True)),
        ),
        mesh=MeshConfig(nr=int(mesh.get("nr", 80)), nt=int(mesh.get("nt", 60))),
        solver=SolverConfig(
            pressure_max_iter=int(solver.get("pressure_max_iter", 100)),
            pressure_tol=float(solver.get("pressure_tol", 1.0e-6)),
            coupled_max_iter=int(solver.get("coupled_max_iter", 8)),
            coupled_tol=float(solver.get("coupled_tol", 1.0e-4)),
            property_max_iter=int(solver.get("property_max_iter", 100)),
            property_tol=float(solver.get("property_tol", 1.0e-5)),
            relaxation_p=float(solver.get("relaxation_p", 0.35)),
            relaxation_T=float(solver.get("relaxation_T", 0.45)),
            min_pressure=float(solver.get("min_pressure", 1.0e5)),
            max_pressure_factor=float(solver.get("max_pressure_factor", 3.0)),
        ),
        thermal=ThermalConfig(
            enabled=bool(thermal.get("enabled", False)),
            model=str(thermal.get("model", "none")),
            wall_temperature=(
                None if thermal.get("wall_temperature") is None else float(thermal.get("wall_temperature"))
            ),
            include_viscous_dissipation=bool(thermal.get("include_viscous_dissipation", False)),
            jt_factor=float(thermal.get("jt_factor", 1.0)),
            wall_relaxation=float(thermal.get("wall_relaxation", 0.0)),
            viscous_heating_coeff=float(thermal.get("viscous_heating_coeff", 0.0)),
            Tmin=float(thermal.get("Tmin", 220.0)),
            Tmax=float(thermal.get("Tmax", 1200.0)),
        ),
        performance=PerformanceConfig(
            force_reference_pressure=str(performance.get("force_reference_pressure", "outlet")),
            stiffness_dh=float(performance.get("stiffness_dh", 0.1e-6)),
            compute_stiffness=bool(performance.get("compute_stiffness", True)),
        ),
        output=OutputConfig(
            dir=str(output.get("dir", f"results/{case['name']}")),
            save_fields=bool(output.get("save_fields", True)),
            save_plots=bool(output.get("save_plots", True)),
        ),
        source_path=source,
    )
    validate_case(cfg)
    return cfg


def validate_case(case: CaseConfig) -> None:
    if case.operating.p_in <= case.operating.p_out:
        raise ValueError("p_in must be greater than p_out for the current leakage convention.")
    if not (case.geometry.ri < case.geometry.rg < case.geometry.ro):
        raise ValueError("Geometry must satisfy ri < rg < ro.")
    if case.geometry.h0 <= 0.0 or case.geometry.hg < 0.0:
        raise ValueError("Film thickness h0 must be positive and groove depth hg must be non-negative.")
    if not (0.0 < case.geometry.groove_width_ratio < 1.0):
        raise ValueError("groove_width_ratio must be between 0 and 1.")
    if case.mesh.nr < 5 or case.mesh.nt < 8:
        raise ValueError("Mesh is too coarse; use nr >= 5 and nt >= 8.")


def replace_case(case: CaseConfig, **changes: Any) -> CaseConfig:
    return replace(case, **changes)
