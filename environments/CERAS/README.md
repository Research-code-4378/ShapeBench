# CERAS Environment (FAST-OAD MDA)

Mixed-variable conceptual design of the CeRAS A320-like reference aircraft (Saves et al., AIAA SciTech 2022, "Multidisciplinary design optimization with mixed categorical variables for aircraft design"). Each evaluation runs a full FAST-OAD multidisciplinary analysis (geometry, mass and CG, aerodynamics, loads, tail sizing, time-step mission). One MDA takes about 60-100 CPU-s.

**Problem:** minimise mission fuel mass subject to 0.05 < static margin < 0.10.

## How it works

```
design.json (10 vars)
      |
      v
FAST-OAD CeRAS case study (fast-oad-cs25):  oad_sizing.yml process
      + CeRAS_missions.yml "MTOW_mission"   + CeRAS_reference_data.xml inputs
      |  only the 10 FAST-OAD inputs below are overridden
      v
evaluate_problem (NLBGS MDA, raises on non-convergence)
      |
      v
case_dir/  oad_process.yml, problem_inputs.xml, problem_outputs.xml, mda.log,
           results.json, geometry.png (top view from oad.aircraft_geometry_plot)
```

The baseline process and data are loaded from the installed `fastoad_cs25` package (`notebooks/02_CeRAS_case_study/data/`), so nothing from FAST-OAD is copied into this repo. The only change to FAST-OAD's process file is `err_on_non_converge=True` on the top-level solver, so an unconverged MDA is reported as a failure instead of returning an unconverged point.

## Design variables

| Key | Range / levels | FAST-OAD input variable |
|-----|----------------|-------------------------|
| `wing_mac_x` | [16, 18] m | `data:geometry:wing:MAC:at25percent:x` |
| `wing_ar` | [5, 11] | `data:geometry:wing:aspect_ratio` |
| `vt_ar` | [1.5, 6] | `data:geometry:vertical_tail:aspect_ratio` |
| `ht_ar` | [1.5, 6] | `data:geometry:horizontal_tail:aspect_ratio` |
| `wing_taper` | [0, 1] | `data:geometry:wing:virtual_taper_ratio` |
| `wing_sweep` | [20, 30] deg | `data:geometry:wing:sweep_25` |
| `cruise_altitude_ft` | {30000, 32000, 34000, 36000} | `data:mission:sizing:main_route:cruise:altitude_input` |
| `engine_count` | {2, 3, 4} | `data:geometry:propulsion:engine:count` |
| `tail_type` | 0 = conventional, 1 = T-tail | `data:geometry:has_T_tail` (same value) |
| `engine_position` | 0 = rear fuselage, 1 = front (under wing) | `data:geometry:propulsion:layout` (1 -> 1, 0 -> 2) |

Notes on the mapping:
- **Wing taper:** `data:geometry:wing:taper_ratio` is a computed output in FAST-OAD (the kinked wing's real taper). The wing taper input is `virtual_taper_ratio`.
- **Cruise altitude:** in the CeRAS `MTOW_mission`, the cruise itself flies at the optimal flight level (capped at FL360). `altitude_input` feeds the aerodynamic Reynolds-number computation. Lower altitude therefore means a higher Reynolds number and slightly lower fuel, so optima select 30000 ft.
- **Continuous optimisers:** the design vector has 10 entries in the order above. `write_design` clips continuous entries and snaps discrete/categorical entries to the nearest level.

Design JSON:

```json
{"wing_mac_x": 16.707, "wing_ar": 11.0, "vt_ar": 4.441, "ht_ar": 3.139, "wing_taper": 0.5696,
 "wing_sweep": 30.0, "cruise_altitude_ft": 30000, "engine_count": 2, "tail_type": 0,
 "engine_position": 1, "name": "design"}
```

## Outputs (`mda.run_mda`)

| Key | FAST-OAD output variable |
|-----|--------------------------|
| `fuel_mass` (kg) | `data:mission:MTOW_mission:needed_block_fuel` |
| `static_margin` | `data:handling_qualities:static_margin` |
| `mtow` (kg) | `data:weight:aircraft:MTOW` |
| `owe` (kg) | `data:weight:aircraft:OWE` |
| `specific_fuel` (1/NM) | `data:mission:MTOW_mission:specific_burned_fuel` |
| `cruise_fuel` (kg) | `data:mission:MTOW_mission:main_route:cruise:fuel` |

The result dict also contains `success`, `error`, `images` and `mission_targets_reached`. An evaluation fails (`success=False`, which the reward maps to -100000) if the MDA raises, does not converge, or returns non-finite outputs.

FAST-OAD's `all_targets_reached` mission flag is recorded but does not decide success. With 3-4 engines the diversion-cruise segment is often interrupted while the MDA still converges. Counting these runs as successful gives the 2,981 successful MDAs out of 3,000 LHS designs reported in the paper.

## Reward

`rewards/fuel_mass.py`: `reward = -fuel_mass - 5000 * violation`. The violation is measured from the nominal [0.05, 0.10] bounds and is only applied beyond a 1e-3 tolerance. A failed MDA gets -100000. Results CSV columns: `fuel_mass_kg`, `static_margin`.

## Install

```bash
uv venv --python 3.11 .venv_ceras && source .venv_ceras/bin/activate
uv pip install -r environments/CERAS/requirements.txt
```

## Run (from the repo root)

```bash
# one design (prints the reference values if a best_result.json sits next to the design)
python -m environments.CERAS.evaluate best_rewards/Ceras/fuel_mass/lbfgsb/best_design.json --out_dir runs/ceras_eval

# benchmark (run_benchmark.py discovers the env by folder name; other frameworks need their own deps)
python run_benchmark.py --framework GA --environment CERAS --reward fuel_mass \
    --n_particles 30 --n_iterations 300 --n_workers 8
```

## Reference results

Best designs from the benchmark runs (`best_rewards/Ceras/fuel_mass/`) evaluated with fast-oad-core 1.11.0 and fast-oad-cs25 0.9.2:

```bash
A=best_rewards/Ceras/fuel_mass
python -m environments.CERAS.evaluate $A/{lbfgsb,GAp,BO,cmaes,ShapeEvolve/ShapeEvolve}/best_design.json \
    --out_dir runs/ceras_validate --workers 5
```

| Method | Benchmark fuel (kg) | Evaluated fuel (kg) | Benchmark SM | Evaluated SM |
|--------|-------------------:|--------------------:|-------------:|-------------:|
| L-BFGS-B | 16728.83 | 16728.59 | 0.04901 | 0.049004 |
| GA | 16677.68 | 16677.44 | 0.04900 | 0.048999 |
| BO | 16677.88 | 16677.64 | 0.04928 | 0.049282 |
| CMA-ES | 16680.72 | 16680.48 | 0.05157 | 0.051571 |
| ShapeEvolve (T-tail) | 17265.27 | 17264.98 | 0.09474 | 0.094740 |

Fuel mass agrees to within 0.3 kg (0.002%) and static margin to 1e-5.

## Surrogate (CERASNet)

`surrogate/generate_dataset.py` draws a seeded Latin hypercube over the 10 variables. Discrete and categorical levels are equally likely. Each sample runs the MDA in parallel worker processes and is appended to `dataset.csv` (inputs, `success`, the 6 outputs, `mission_targets_reached`, `error`). Rerunning the same command resumes, skipping finished samples.

`surrogate/train_cerasnet.py` trains a 4-layer MLP (10 -> 128 -> 128 -> 128 -> 6, ReLU, Adam, z-scored inputs and outputs) on the successful rows with a seeded 80/20 split. It reports per-output test RMSE, MAE, nRMSE = RMSE / (max - min) of the test targets, and Pearson r.

```bash
# full dataset: 3000 MDAs. About 14 h with 8 workers on a 10-core laptop (~110 CPU-s per MDA under load),
# about 1 h on a 64-core node.
python -m environments.CERAS.surrogate.generate_dataset --n_samples 3000 --seed 0 --workers 8 \
    --out_dir environments/CERAS/surrogate/data
python -m environments.CERAS.surrogate.train_cerasnet --data environments/CERAS/surrogate/data/dataset.csv \
    --out_dir environments/CERAS/surrogate/model
```

## Files

```
CERAS/
  environment.py        CERASEnvironment (BaseEnvironment); _run_sim is the reward's simulation primitive
  mda.py                FAST-OAD MDA wrapper: variable mapping, run, outputs, geometry PNG
  design_actions.py     keys, bounds/levels, clip/snap, Gaussian sampling, design JSON I/O
  agent.py              LLM design proposal (Gemini or pluggable backend)
  prompt_blocks.py      context formatting for LLM frameworks
  prompts/              generation prompt (gaussain_ceras.py) and response format (base.py)
  rewards/fuel_mass.py  fuel-mass reward
  evaluate.py           CLI: evaluate design JSONs, compare with reference results
  surrogate/            CERASNet dataset generation and training
  requirements.txt      pinned dependencies
```
