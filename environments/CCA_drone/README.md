# CCA Drone Environment (COCOANet)

Aerodynamic shape optimisation of a Collaborative Combat Aircraft (CCA) with the
COCOANet Transolver surrogate and nTop parametric geometry (paper App. C.8, D.6).
This folder also contains the full high-fidelity data pipeline used to build the
COCOANet dataset: nTop geometry sampling, MeshLib healing, Flow360 RANS, the grid
convergence study (Fig. 16), and the Flow360 verification runs of the final designs.

- Dataset + pretrained model: [huggingface.co/datasets/ShapeBench/COCOANet](https://huggingface.co/datasets/ShapeBench/COCOANet)
  (401 geometries, Flow360 runs, `dataset_samples.csv`, `processed_v2/` train/test tensors, `cca_drone_Transolver.pt`, `norm_stats.pt`)
- The same checkpoint and normalisation stats are bundled in `model/`.

## Layout

```
CCA_drone/
├── environment.py          CCADroneEnvironment (BaseEnvironment)
├── design_actions.py       16 geometry keys, bounds, NACA mapping, design JSON I/O
├── agent.py, prompt_blocks.py   LLM optimiser prompts
├── rewards/                cca_ld_ratio_single, cca_ld_ratio_4pt, cca_{max_ld,min_cd}_cl_{1,3,5}pt, cca_case6_*, aero_perf
├── model/                  Transolver.py, layers/, cca_drone_Transolver.pt, norm_stats.pt
├── ntop_utils/             nTop driver (run_design.py), batch meshing, MeshLib healing
├── src/predict_single_case.py   surrogate vs Flow360 on one dataset case
├── validation/             surrogate vs CFD (dataset cases + final optimised designs)
├── visualization/          design renders / overlays
└── data_generation/
    ├── ntop/               CCA_dataset_generation_fixed.ntop, parameter_bounds.json (Table 8), input_template.json
    ├── sampling/           generate_samples.py (LHS geometry), generate_input_files.py, generate_flight_params.py
    ├── mesh_repair/        repair_pipeline.py (MeshLib repair + QEM decimation for grid studies)
    └── flow360/            run_sweep.py, check_status.py, download_results.py,
                            grid_convergence/ (Fig. 16), verification/ (final designs)
```

## Evaluation pipeline

```
design JSON (16 geometry + velocity_magnitude, alpha, altitude_m)
  → ntop_utils/ntop_mesh_generator.py → ntopcl → design.stl (mm, cached per geometry)
  → environment._run_surrogate: full-mesh Transolver, per-vertex features
        [16 geometry, log10(Re), Mach, alpha, normals] → Cp, CfVec
  → area-weighted integration → CL, CD, L/D  (S_ref = 1 m², the dataset normalisation)
  → reward.evaluate → (reward, results)
```

`naca_code` is a continuous index in [0, 3] for the optimisers. It is rounded to
`NACA_OPTIONS = [1412, 12, 2408, 4412]`, and the 4-digit code is what both nTop and the
surrogate receive (the surrogate was trained on the codes).

## Running

```bash
pip install torch pyvista numpy scipy python-dotenv meshlib
cp environments/CCA_drone/ntop_utils/.env.template environments/CCA_drone/ntop_utils/.env   # ntopcl path + nTop credentials

python run_benchmark.py --framework BO_torch --environment CCA_drone --reward cca_ld_ratio_single
```

Geometry generation needs a licensed nTop CLI (`ntopcl`). Surrogate inference alone runs
on CPU or GPU (~4 s per full-mesh evaluation on CPU).

## High-fidelity data pipeline

| Step | Script | Settings |
|---|---|---|
| Geometry sampling | `data_generation/sampling/generate_samples.py ntop/parameter_bounds.json 2500 samples.json` | LHS, seed 42, Table 8 bounds |
| nTop input files | `data_generation/sampling/generate_input_files.py ntop/input_template.json samples.json params/` | |
| Surface meshes | `ntop_utils/generate_meshes.py --input_dir params --output_dir surface_meshes` | `CCA_dataset_generation_fixed.ntop` |
| Mesh healing | `ntop_utils/heal_single.py --input_dir surface_meshes --output_dir cases` | MeshLib local repair |
| Flight conditions | `data_generation/sampling/generate_flight_params.py cases --per_case 10` | LHS over Table 9: V 17.15–171.5 m/s, α −8–10°, h 0–10 km |
| Flow360 RANS | `data_generation/flow360/run_sweep.py cases/case_N/design_N.stl cases/case_N/params_K.json` | SA RANS, steady, 3500 steps, BL growth 1.2, first layer 17.87 µm, wall function, automated farfield |
| Status / results | `flow360/check_status.py <dir>`, `flow360/download_results.py <case_id> <out>` | `flow360_api_key` in `.env` |

Requirements for Flow360: `pip install flow360==25.6.6 python-dotenv`.

**Grid convergence (Fig. 16).** `data_generation/flow360/grid_convergence/` holds the
params, Flow360 run records and converged forces for the healed-mesh study
(V = 170.15 m/s, α = 5°, wall function, first layer scaled with surface resolution;
522k faces ↔ 17.87 µm). `python plot_grid_convergence.py` regenerates the figure.
From 522k to 900k surface elements CL changes by 0.9% and CD by 1.4%.

**Verification of optimised designs.** `data_generation/flow360/verification/<method>/flow360_params.json`
are the Flow360 inputs (V = 50 m/s, α = 4°, h = 500 m, actual reference area and MAC) for each
method's final design. `validation/final_designs_fullmesh_vs_cfd.txt` compares the full-mesh
surrogate with these Flow360 results; `validation/surrogate_vs_cfd/` compares surrogate and CFD
fields on held-out dataset cases.

## Provenance notes

- The production nTop file used during optimisation (`CCA_generation_fixed_552k.ntop`) was not
  recovered; `CCA_dataset_generation_fixed.ntop` exposes the identical 16 inputs and STL output.
- `generate_flight_params.py` reimplements the flight-condition sampling from the paper
  definition; the exact conditions used for every dataset run are in `dataset_samples.csv` on Hugging Face.
- The surrogate training scripts are not included; training followed the Neural-Solver-Library
  Transolver setup (model hyper-parameters in `environment._load_model`), with the train/test
  tensors and normalisation stats published on Hugging Face.
