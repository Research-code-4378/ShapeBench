# STA: Supersonic Transport Aircraft (SUAVE VLM)

Mixed-variable conceptual design of a supersonic transport (paper App. C.7, D.7, Table 12), evaluated
with SUAVE's vortex-lattice method (VLM).

## Problem

Maximise aerodynamic efficiency of a supersonic transport (fuselage + main wing + vertical and
horizontal tail + optional canard) at cruise (Mach 1.5, 50,000 ft by default; each task fixes its own
Mach and angle of attack). Outputs: `CL`, `CDi` (VLM induced drag, which at supersonic Mach includes
drag due to lift), `LtoD = CL / CDi`.

| Key | Type | Range | Meaning |
|---|---|---|---|
| `if_cranked` | bool (0/1) | | two-segment cranked wing (1) or single-sweep wing (0) |
| `if_Ttail` | bool (0/1) | | horizontal tail on the fin tip (1) or on the fuselage (0) |
| `if_canard` | bool (0/1) | | add a canard |
| `sweep_in_deg` | float | 10-50 | inboard quarter-chord sweep, Λ_in (whole wing if not cranked) |
| `sweep_out_deg` | float | 10-70 | outboard quarter-chord sweep, Λ_out (cranked only) |
| `canard_x_frac` | float | 0.1-0.4 | canard root LE x / fuselage length, p_canard (canard only) |
| `wing_x_frac` | float | 0.4-0.7 | wing root mid-chord x / fuselage length, p_wing |
| `break_chord_frac` | float | 0.1-0.9 | crank chord / root chord, c_break (cranked only) |
| `break_span_frac` | float | 0.1-0.7 | crank span station / semi-span, s_break (cranked only) |

Inactive variables (e.g. `sweep_out_deg` when `if_cranked=0`) are stored but do not affect the geometry.
Gradient-free optimizers see a 9-D box with booleans relaxed to [0, 1]; `write_design` rounds them at 0.5.

## Vehicle (`sta_vlm.py`)

Fixed dimensions follow SUAVE's Concorde vehicle (`regression/scripts/Vehicles/Concorde.py`):
fuselage 61.66 m long, 2.88 m wide, 3.32 m high; main wing root chord 33.8 m, tip chord 1.1 m,
semi-span 12.8 m, 0.8 m below the fuselage axis; vertical tail root chord 14.5 m, tip 2.7 m,
height 6 m at x = 42 m. Horizontal tail: root 5.0 m, tip 1.5 m, semi-span 4.5 m, 45° quarter-chord
sweep, at x = L - 6 m on the fuselage or on the fin-tip leading edge for the T-tail. Canard: root 4.0 m,
tip 1.2 m, semi-span 3.5 m, 45° sweep, 0.6 m above the axis. All surfaces are flat (no camber, twist or
incidence). `CL`/`CDi` are referenced to the main-wing planform area, which changes with the crank geometry.

Solver: `SUAVE.Methods.Aerodynamics.Common.Fidelity_Zero.Lift.VLM` with 30 spanwise x 10 chordwise
vortices per surface (linear spanwise spacing), fuselage modelled, full leading-edge suction, float64,
US Standard 1976 atmosphere. Without rotation rates the inviscid VLM coefficients depend only on Mach
and angle of attack, so altitude does not change the results. One evaluation takes ~0.4-0.7 s on one core.

`run_sim(design_path, case_dir, aoa=2.5, mach=1.5)` (in `environment.py`) is the simulation primitive
passed to rewards. It returns `{'CL', 'CDi', 'LtoD', 'aoa', 'mach', 'S_ref', 'images'}`, writes
`vlm_results.json` and `planform.png` (top view of VLM panels coloured by lifting pressure) to
`case_dir`, and raises on non-finite results.

## Rewards (`rewards/`)

21 tasks. Tasks named `*_mXX_aYY` use Mach `X.X` and α `Y.Y`°; tasks without a suffix use the `run_sim`
defaults. Shared helpers in `_flight_utils.py`:

- `FAIL_REWARD = -5.0`
- `run_point(run_sim, design_path, case_dir, aoa, mach) -> (raw, CL, CDi, LtoD)`; each flight point
  runs in its own sub-directory `case_dir/aoa{aoa}_mach{mach}`.
- `metric_payload(raw, cl, cdi, ld, reward, **extra) -> {'metrics', 'images', 'feedback'}`.
- `_NoPromptReward`: `BaseReward` that uses the environment's default prompt blocks.

## Install

```bash
uv venv -p 3.11 .venv_sta && source .venv_sta/bin/activate     # or python3.11 -m venv
pip install -r environments/STA/requirements.txt
pip install --no-build-isolation "SUAVE @ git+https://github.com/ShapeBench/SUAVE@698a416d50fe2c19380b8fba067d45ca2060ad7d#subdirectory=trunk"
```

The SUAVE fork commit is `698a416` (branch `v31_shapevolve`: scipy-compat patches plus numpy-2 fixes to
`VLM.py`). numpy is pinned to 1.26 because the fork's supersonic kernel uses `np.bool8`.

## Run

```bash
python run_benchmark.py --framework GA --environment STA --reward ld_ratio_basic --n_particles 30 --n_iterations 3
python run_benchmark.py --framework ShapeEvolve --environment STA --reward multipoint_avg_drag_reduction ...
```

Benchmark runs use an optimizer budget of 80 evaluations per attempt.

## Reference results

Baseline design: Λ_in 45°, Λ_out 60°, p_wing 0.55, p_canard 0.25, c_break 0.4, s_break 0.4, at M 1.5 and α 2.5°.

| cranked | T-tail | canard | CL | CDi | L/D |
|---|---|---|---|---|---|
| 0 | 0 | 0 | 0.1101 | 0.00386 | 28.5 |
| 0 | 0 | 1 | 0.1086 | 0.00381 | 28.5 |
| 0 | 1 | 0 | 0.1175 | 0.00416 | 28.3 |
| 0 | 1 | 1 | 0.1176 | 0.00418 | 28.2 |
| 1 | 0 | 0 | 0.1043 | 0.00316 | 33.0 |
| 1 | 0 | 1 | 0.1023 | 0.00312 | 32.7 |
| 1 | 1 | 0 | 0.1096 | 0.00337 | 32.5 |
| 1 | 1 | 1 | 0.1095 | 0.00343 | 32.0 |

Mach / α (non-cranked baseline): M 1.2: L/D 51.8 / 31.0 / 22.2 at α 1.5 / 2.5 / 3.5°;
M 1.5: 47.5 / 28.5 / 20.3; M 1.8: 45.0 / 27.0 / 19.3.
300 uniform random designs at M 1.5, α 2.5°: CL 0.077-0.170, CDi 0.0021-0.0058, L/D 23.0-41.7 (median 26.3).

Solver behaviour:
- For a supersonic leading edge (LE sweep < 90° - asin(1/M), 48.2° at M 1.5) linear theory recovers no
  leading-edge suction and `CDi = CL * tan(α)`, so L/D = 1/tan(α) (22.9 at 2.5°) regardless of planform.
  This produces flat regions and a kink where the leading edge becomes subsonic.
- SUAVE moves the nearest spanwise vortex station onto the crank, so L/D varies by about ±1.5 % in
  small steps of `break_span_frac`.
- Results vary smoothly with the other continuous variables. `wing_x_frac` and `canard_x_frac` act only
  through interference between surfaces and have small effects.

## STANet surrogate (`surrogate/`)

STANet (App. C.7) is a Transolver mapping (design variables, Mach, α, panel normals) at VLM surface
points to [CL, CDi]. Per-point outputs are mean-pooled. The model code is imported from
`environments/BlendedNet/model/`. The VLM surfaces are flat, so the normals are ±z (horizontal
surfaces) or ±y (fin, fuselage side sheet).

```bash
# LHS over 9 design variables + Mach [1.2, 1.8] + α [1, 4]°; deterministic in (n, seed); resumable.
python environments/STA/surrogate/generate_dataset.py --n-samples 3000 --seed 0 --out data/sta_vlm_lhs.csv
# ~0.3 s per sample per core: ~15-20 min with 10 workers.

python environments/STA/surrogate/train_stanet.py --data data/sta_vlm_lhs.csv --out-dir data/stanet --device cuda
# ~0.05 s per sample-epoch on CPU (200 epochs on ~2,900 samples ~ 7-8 h CPU); use a GPU.
```

Failed VLM runs are recorded in the CSV's `status` column and excluded from training.

## Files

`environment.py` (`STAEnvironment`, `run_sim`), `sta_vlm.py` (vehicle builder, VLM call, planform plot),
`design_actions.py` (bounds, Gaussian sampling, design JSON I/O), `agent.py`, `prompt_blocks.py`,
`prompts/` (`base.py`, `gaussain_sta.py`), `rewards/` (21 tasks + `_flight_utils.py`),
`surrogate/`, `requirements.txt`.
