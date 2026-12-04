"""
Generate CCA drone surface meshes from flat ShapeEvolve design params via nTop.

Mirrors BlendedNet/mesh_generator.py but drives nTop/run_design.py instead of
OpenVSP.  Converts the flat ShapeEvolve design dict → inputs-array JSON format
expected by run_design.py, calls it as a subprocess, and returns the resulting
PyVista PolyData in mm (matching _run_surrogate's expectation).

Usage:
    from environments.CCA_drone.ntop_utils.ntop_mesh_generator import generate_mesh
    mesh = generate_mesh(params, cache_dir="path/to/cache")
"""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pyvista as pv

from ..design_actions import naca_from_index

_RUN_DESIGN   = Path(__file__).parent / "run_design.py"
_DEFAULT_NTOP = Path(__file__).resolve().parents[1] / "data_generation" / "ntop" / "CCA_dataset_generation_fixed.ntop"

# Maps flat GEO_KEYS → nTop inputs-array schema (order must match dataset JSON).
_PARAM_SCHEMA = [
    ("dihedral_angle",    "Dihedral angle",    "real", "deg"),
    ("max_wing_blend",    "Max Wing Blend",    "real", "mm"),
    ("inlet_angle_1",     "Inlet Angle 1",     "real", "deg"),
    ("inlet_angle_2",     "Inlet Angle 2",     "real", "deg"),
    ("wing_position",     "Wing Position",     "real", None),
    ("rear_point_x",      "Rear Point",        "point", "mm"),   # value = [x, 0, 0]
    ("inlet_location",    "Inlet Location",    "real", None),
    ("naca_code",         "NACA 4-digit code", "text", None),    # float idx → NACA code
    ("fore_top_angle",    "Fore Top Angle",    "real", "deg"),
    ("aft_top_angle",     "Aft Top Angle",     "real", "deg"),
    ("top_height_aft",    "Top Height Aft",    "real", "mm"),
    ("bottom_height_aft", "Bottom Height Aft", "real", "mm"),
    ("wing_span",         "Wing span",         "real", "mm"),
    ("rear_tail_offset",  "Rear tail offset",  "real", "mm"),
    ("root_chord",        "Root Chord",        "real", "mm"),
    ("tail_root_chord",   "Tail Root chord",   "real", "mm"),
]


def _flat_to_inputs_array(params: dict, output_stl: str = "design.stl") -> dict:
    """Convert flat ShapeEvolve design dict → nTop inputs-array JSON dict.

    ``output_stl`` is a relative filename; run_design.py resolves it to an
    absolute path inside the output directory.
    """
    inputs = []
    for flat_key, ntop_name, typ, units in _PARAM_SCHEMA:
        val = float(params[flat_key])
        entry = {"description": "", "name": ntop_name, "type": typ}
        if units:
            entry["units"] = units
        if typ == "point":
            entry["value"] = [val, 0.0, 0.0]
        elif typ == "text":
            entry["value"] = str(naca_from_index(val))
        else:
            entry["value"] = val
        inputs.append(entry)
    # STL output (run_design.py resolves this relative to output_dir)
    inputs.append({"description": "", "name": "File Path_0",
                   "type": "file_path", "value": output_stl})
    return {"inputs": inputs}


def _resolve_ntop_file() -> Path:
    """Resolve nTop file path: NTOP_FILE env var → ntop_utils/.env → default."""
    if "NTOP_FILE" in os.environ:
        return Path(os.environ["NTOP_FILE"])
    env_file = Path(__file__).parent / ".env"
    if env_file.exists():
        for line in env_file.read_text().splitlines():
            line = line.strip()
            if line.startswith("ntop_file="):
                return Path(line.split("=", 1)[1].strip())
    return _DEFAULT_NTOP


def generate_mesh(params: dict, cache_dir: str | None = None) -> pv.PolyData:
    """
    Generate a CCA drone surface mesh for the given flat ShapeEvolve params.

    Parameters
    ----------
    params : dict
        Must contain all 16 GEO_KEYS from design_actions.py.
    cache_dir : str, optional
        Directory for caching generated STLs.  If the same geometry tag already
        has an STL, it is reused without re-running nTop.

    Returns
    -------
    pv.PolyData
        Triangulated surface mesh with coordinates in **mm** (as expected by
        _run_surrogate in environment.py).
    """
    if not _RUN_DESIGN.exists():
        raise FileNotFoundError(
            f"run_design.py not found at {_RUN_DESIGN}. "
            "Ensure ntop_utils/run_design.py exists."
        )
    ntop_file = _resolve_ntop_file()
    if not ntop_file.exists():
        raise FileNotFoundError(
            f"nTop file not found: {ntop_file}. "
            "Set NTOP_FILE env var or update ntop_utils/.env."
        )

    # Cache tag: abbreviated key+value string for all 16 geo params
    tag = "_".join(f"{k[:4]}{float(params[k]):.1f}" for k, *_ in _PARAM_SCHEMA)

    _cleanup_dir = None
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
        output_dir = os.path.join(cache_dir, f"design_{tag[:100]}")
    else:
        output_dir = tempfile.mkdtemp()
        _cleanup_dir = output_dir

    stl_path = os.path.join(output_dir, "design.stl")

    try:
        if not os.path.exists(stl_path) or os.path.getsize(stl_path) == 0:
            os.makedirs(output_dir, exist_ok=True)
            inputs_json = _flat_to_inputs_array(params)
            fd2, json_path = tempfile.mkstemp(suffix=".json")
            try:
                with os.fdopen(fd2, "w") as f:
                    json.dump(inputs_json, f, indent=2)
                result = subprocess.run(
                    [sys.executable, str(_RUN_DESIGN),
                     json_path, str(ntop_file), output_dir],
                    capture_output=True, text=True, timeout=600,
                )
            finally:
                try:
                    os.unlink(json_path)
                except OSError:
                    pass

            if result.returncode != 0:
                raise RuntimeError(
                    f"nTop mesh generation failed (exit {result.returncode}):\n"
                    f"stdout: {result.stdout[-2000:]}\nstderr: {result.stderr[-2000:]}"
                )
            if not os.path.exists(stl_path) or os.path.getsize(stl_path) == 0:
                raise RuntimeError(
                    f"nTop exited 0 but STL not produced at {stl_path}.\n"
                    f"stdout: {result.stdout[-1000:]}"
                )

        return pv.read(stl_path)   # coords in mm

    finally:
        if _cleanup_dir is not None:
            import shutil
            try:
                shutil.rmtree(_cleanup_dir, ignore_errors=True)
            except OSError:
                pass
