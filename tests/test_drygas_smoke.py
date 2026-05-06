from pathlib import Path

from dataclasses import replace

from drygas.config import load_case
from drygas.coupling import solve_case


def test_yuan_case_smoke():
    root = Path(__file__).resolve().parents[1]
    case = load_case(root / "config" / "design_base.yaml")
    case = replace(
        case,
        mesh=replace(case.mesh, nr=16, nt=12),
        solver=replace(case.solver, pressure_max_iter=20, pressure_tol=1.0e-4),
        thermal=replace(case.thermal, enabled=False, model="none"),
        performance=replace(case.performance, compute_stiffness=False),
    )
    result = solve_case(case)
    assert result["p"].shape == (case.mesh.nr, case.mesh.nt)
    assert result["performance"]["opening_force_N"] > 0.0
    assert result["performance"]["leakage_rate_kg_s"] >= 0.0
