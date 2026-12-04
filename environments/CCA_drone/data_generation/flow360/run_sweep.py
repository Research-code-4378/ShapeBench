"""
Flow360 RANS sweep for one CCA surface mesh (paper App. C.8).

Uploads a surface STL, generates the volume mesh (BL growth 1.2, first-layer
thickness from params), runs steady Spalart-Allmaras RANS for each sweep value,
and writes run_result.json (surface/volume mesh and case IDs) next to params.json.

Usage:
    python run_sweep.py <mesh.stl> <params.json>

params.json keys (see verification/*/flow360_params.json):
    job_name, length_unit, max_steps, use_wall_function,
    volume_mesh_params.{boundary_layer_growth_rate, boundary_layer_first_layer_thickness [m]},
    velocity_magnitude [m/s], alpha [deg], beta [deg], altitude_m [m, ISA],
    reference_geometry.{moment_center [m], moment_length [m], area [m^2]},
    sweep_schema.{variable, values, unit}   (unit: "fl.u.deg" | "fl.u.m/fl.u.s")

Requires flow360_api_key in a .env file or the environment.
"""

import os
import json
import argparse
from datetime import datetime, timezone
from pathlib import Path
from dotenv import load_dotenv
import flow360 as fl
from flow360.log import log

load_dotenv()
fl.configure(apikey=os.getenv("flow360_api_key"))

vol_fields = ["Mach", "Cp", "mut", "mutRatio", "primitiveVars", "qcriterion"]
surf_fields = ["Cp", "yPlus", "Cf", "CfVec", "primitiveVars", "wallDistance"]
SWEEP_UNITS = {"fl.u.deg": fl.u.deg, "fl.u.m/fl.u.s": fl.u.m / fl.u.s}


def make_params_from_surface_mesh(surface_mesh_object, p):
    vm = p['volume_mesh_params']
    ref = p['reference_geometry']
    with fl.SI_unit_system:
        far_field_zone = fl.AutomatedFarfield()
        params = fl.SimulationParams(
            meshing=fl.MeshingParams(
                defaults=fl.MeshingDefaults(
                    boundary_layer_growth_rate=vm['boundary_layer_growth_rate'],
                    boundary_layer_first_layer_thickness=vm['boundary_layer_first_layer_thickness'],
                    surface_max_edge_length=1.01,
                ),
                volume_zones=[far_field_zone],
            ),
            reference_geometry=fl.ReferenceGeometry(
                moment_center=tuple(ref['moment_center']), moment_length=ref['moment_length'], area=ref['area'],
            ),
            operating_condition=fl.AerospaceCondition(
                velocity_magnitude=p['velocity_magnitude'],
                alpha=p['alpha'] * fl.u.deg,
                beta=p['beta'] * fl.u.deg,
                thermal_state=fl.ThermalState.from_standard_atmosphere(altitude=p['altitude_m'] * fl.u.m),
            ),
            time_stepping=fl.Steady(max_steps=p['max_steps'], CFL=fl.AdaptiveCFL()),
            models=[
                fl.Wall(surfaces=[surface_mesh_object["*"]], use_wall_function=p['use_wall_function']),
                fl.Freestream(surfaces=[far_field_zone.farfield]),
                fl.Fluid(
                    navier_stokes_solver=fl.NavierStokesSolver(),
                    turbulence_model_solver=fl.SpalartAllmaras(),
                ),
            ],
            outputs=[
                fl.VolumeOutput(output_format="tecplot", output_fields=vol_fields),
                fl.SurfaceOutput(surfaces=[surface_mesh_object["*"]], output_fields=surf_fields, output_format="tecplot"),
            ],
        )
    return params


def launch_sweep(params, project, sweep_schema):
    """Launch one case per sweep value. Returns list of dicts with case_id and sweep value."""
    variable = sweep_schema['variable']
    unit = SWEEP_UNITS[sweep_schema['unit']]
    cases = []
    for value in sweep_schema['values']:
        setattr(params.operating_condition, variable, value * unit)
        project.run_case(params=params, name=f"{variable}_case ", use_beta_mesher=True)
        case_id = project.case.id
        log.info(f"The case ID is: {case_id} with {variable}={value}")
        cases.append({"case_id": case_id, variable: value})
    return cases


def save_run_record(params_json_path, mesh_path, p, surface_mesh_id, volume_mesh_id, cases):
    record = {
        "submitted_at":    datetime.now(timezone.utc).isoformat(),
        "job_name":        p['job_name'],
        "stl_file":        str(Path(mesh_path).resolve()),
        "params_file":     str(Path(params_json_path).resolve()),
        "surface_mesh_id": surface_mesh_id,
        "volume_mesh_id":  volume_mesh_id,
        "sweep_variable":  p['sweep_schema']['variable'],
        "cases":           cases,
    }
    out_path = Path(params_json_path).parent / "run_result.json"
    out_path.write_text(json.dumps(record, indent=2))
    log.info(f"Run record saved to: {out_path}")


def main():
    parser = argparse.ArgumentParser(description='Run Flow360 sweep with surface mesh and parameters')
    parser.add_argument('mesh_path', help='Path to surface mesh file')
    parser.add_argument('params_json', help='Path to JSON parameters file')
    args = parser.parse_args()

    p = json.loads(Path(args.params_json).read_text())
    project = fl.Project.from_surface_mesh(args.mesh_path, p['job_name'], length_unit=p['length_unit'])
    surface_mesh = project.surface_mesh
    params = make_params_from_surface_mesh(surface_mesh, p)
    project.generate_volume_mesh(params, use_beta_mesher=True)

    vm = project.volume_mesh
    log.info(f"The volume mesh contains the following boundaries:{vm.boundary_names}")
    log.info(f"The volume mesh ID is: {vm.id}")

    cases = launch_sweep(params, project, p['sweep_schema'])
    save_run_record(args.params_json, args.mesh_path, p, surface_mesh.id, vm.id, cases)


if __name__ == "__main__":
    main()
