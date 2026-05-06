# Dry Gas Seal Quasi-3D Solver

This folder contains a fresh Python implementation based on
`自编Python干气密封准三维程序与文献验证实现框架.md`.

The first version implements:

- YAML case input
- spiral groove film thickness on an `r-theta` mesh
- non-isothermal compressible Reynolds pressure solver
- CO2 properties through CoolProp with ideal-gas fallback
- average film velocities
- leakage rate, opening force, and film stiffness
- field CSV/NPZ output and contour plots
- physical annulus contour plots
- simple validation and parameter sweep scripts

For a beginner-friendly explanation of the implementation, read
`技术手册_小白版.md`.

Run a baseline case:

```bash
python scripts/run_case.py --config config/literature_yuan_2024.yaml
```

Run validation:

```bash
python scripts/run_validation.py --validation jiang_2023
```

Run a sweep:

```bash
python scripts/run_sweep.py --config config/design_base.yaml --param spiral_angle_deg 15 20 25 30 35
```
