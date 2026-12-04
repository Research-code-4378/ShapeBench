"""
CCA Drone Transolver surrogate environment for ShapeEvolve.

Pipeline
--------
Given a design JSON (16 geometry params + 3 flight params — no stl_path needed):

  1. Generate STL surface mesh via nTop (ntop_utils/ntop_mesh_generator.py).
     The mesh is cached in-process by geometry key; only alpha & flight
     conditions change within a multi-point evaluation, not the geometry.
  2. Run full-mesh Transolver inference (all ~225k vertices, no subsampling).
     Features per vertex: 16 geo params + 3 flow features + 3 normals = 22.
     Outputs: CfVecX, CfVecY, CfVecZ, Cp  (shape P×4).
  3. Area-weight integrate predicted fields → CL, CD, L/D
     using S_ref = 1.0 m² (matching dataset normalisation; correct for
     relative ranking across designs).
  4. Return metric dict and optional pressure/friction images.
"""

import fcntl
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

from environments.base import BaseEnvironment
from environments.base_reward import BaseReward
from . import prompt_blocks

# ── paths ──────────────────────────────────────────────────────────────────────

ENV_DIR   = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(ENV_DIR, "model")

_CKPT = Path(MODEL_DIR) / "cca_drone_Transolver.pt"
_NORM_CACHE = Path(MODEL_DIR) / "norm_stats.pt"

# Serialise model loading across parallel workers on the same node.
_LOCK_FILE = "/tmp/cca_drone_transolver_import.lock"

sys.path.insert(0, MODEL_DIR)

with open(_LOCK_FILE, "a") as _lf:
    fcntl.lockf(_lf, fcntl.LOCK_EX)
    try:
        from Transolver import Model as _TransolverModel
    finally:
        fcntl.lockf(_lf, fcntl.LOCK_UN)

import torch   # noqa: E402  (after path manipulation)

# ── module-level state ─────────────────────────────────────────────────────────

_model  = None
_norm   = None
_device = None

# In-process geometry cache: tuple(geo_params) → pyvista.PolyData (in mm)
_mesh_cache: dict = {}


# ── ISA atmosphere ─────────────────────────────────────────────────────────────

_GAMMA = 1.4; _R = 287.058; _T0 = 288.15; _P0 = 101325.0
_L0 = -0.0065; _G0 = 9.80665; _MU_REF = 1.716e-5; _T_REF = 273.15; _S = 110.4


def _isa(alt: float):
    T   = _T0 + _L0 * alt
    P   = _P0 * (T / _T0) ** (-_G0 / (_L0 * _R))
    rho = P / (_R * T)
    a   = float(np.sqrt(_GAMMA * _R * T))
    mu  = _MU_REF * (T / _T_REF) ** 1.5 * (_T_REF + _S) / (T + _S)
    return rho, a, mu


# ── geometry ───────────────────────────────────────────────────────────────────

def _vertex_normals_and_areas(pts_mm: np.ndarray, conn: np.ndarray):
    """
    Compute area-weighted vertex normals and vertex Voronoi areas.

    Parameters
    ----------
    pts_mm : (N, 3) float32 — vertex coordinates in mm
    conn   : (T, 3) int32   — triangle vertex indices

    Returns
    -------
    vn       : (N, 3) float32 — unit vertex normals
    area_m2  : (N,)   float32 — vertex area contributions in m²
    wetted   : float          — total wetted area in m²
    """
    v0, v1, v2 = pts_mm[conn[:, 0]], pts_mm[conn[:, 1]], pts_mm[conn[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)                   # face normals (mm²)
    tri_area = np.linalg.norm(fn, axis=1) / 2.0        # mm²

    N = len(pts_mm)
    va = np.zeros(N, dtype=np.float64)
    for col in range(3):
        np.add.at(va, conn[:, col], tri_area / 3.0)
    area_m2 = (va * 1e-6).astype(np.float32)
    wetted  = float(np.sum(tri_area) * 1e-6)

    vn = np.zeros((N, 3), dtype=np.float64)
    for col in range(3):
        np.add.at(vn, conn[:, col], fn)
    norm = np.linalg.norm(vn, axis=1, keepdims=True)
    np.maximum(norm, 1e-12, out=norm)
    vn /= norm
    return vn.astype(np.float32), area_m2, wetted


# ── normaliser ─────────────────────────────────────────────────────────────────

def _load_normalizer():
    stats = torch.load(_NORM_CACHE, map_location="cpu")
    return stats["mfx"], stats["sfx"], stats["my"], stats["sy"]


# ── model loading ─────────────────────────────────────────────────────────────

def _load_model():
    global _model, _norm, _device
    if _model is not None:
        return

    _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    class _Args:
        space_dim = 3;  fun_dim = 22;  out_dim = 4
        n_hidden = 256; n_head = 8;    n_heads = 8
        mlp_ratio = 2;  n_layers = 8;  slice_num = 64
        ref = 8;        unified_pos = 0; time_input = False
        dropout = 0.0;  shapelist = None; act = "gelu"
        geotype = "unstructured"

    _model = _TransolverModel(_Args()).to(_device)
    ckpt = torch.load(str(_CKPT), map_location=_device)
    state = ckpt.get("model_state_dict", ckpt)
    state = {k.replace("module.", ""): v for k, v in state.items()}
    _model.load_state_dict(state)
    _model.eval()

    _norm = _load_normalizer()
    print(f"[CCA env] model loaded on {_device}", flush=True)


# ── surrogate inference ────────────────────────────────────────────────────────

def _run_surrogate(mesh, geo_params: list, flow: np.ndarray) -> dict:
    """
    Full-mesh Transolver inference.

    Parameters
    ----------
    mesh       : pyvista.PolyData  (coords in mm)
    geo_params : list of 16 floats
    flow       : (3,) float32 — [log10(Re), Mach, alpha_deg]

    Returns
    -------
    dict with keys: pred (P,4), normals (P,3), area_m2 (P,), wetted_area_m2
    """
    import pyvista as pv

    _load_model()

    pts = np.array(mesh.points, dtype=np.float32)
    conn = mesh.faces.reshape(-1, 4)[:, 1:].astype(np.int32)

    vn, area_m2, wetted = _vertex_normals_and_areas(pts, conn)

    N = len(pts)
    x_min = float(pts[:, 0].min())
    x_max = float(pts[:, 0].max())
    scale_mm = max(x_max - x_min, 1.0)

    xn = (pts[:, 0] - x_min) / scale_mm
    yn = pts[:, 1] / scale_mm
    zn = pts[:, 2] / scale_mm
    pos = np.stack([xn, yn, zn], axis=1).astype(np.float32)

    geo_b  = np.broadcast_to(np.array(geo_params, dtype=np.float32)[None], (N, 16)).copy()
    flow_b = np.broadcast_to(flow[None], (N, 3)).copy()
    fx_np  = np.concatenate([geo_b, flow_b, vn], axis=1).astype(np.float32)

    mfx, sfx, my, sy = _norm
    fx_t  = torch.tensor(fx_np).unsqueeze(0).to(_device)
    pos_t = torch.tensor(pos).unsqueeze(0).to(_device)
    fx_n  = (fx_t - mfx.to(_device)) / sfx.to(_device)

    with torch.no_grad():
        out_n = _model(pos_t, fx_n).squeeze(0)
    pred = (out_n * sy.to(_device) + my.to(_device)).cpu().numpy()

    return {"pred": pred, "normals": vn, "area_m2": area_m2, "wetted_area_m2": wetted}


# ── integration ────────────────────────────────────────────────────────────────

def _integrate_cl_cd(result: dict, alpha_rad: float, S_ref_m2: float = 1.0) -> dict:
    """
    Area-weighted integration of predicted fields → CL, CD.

    result["pred"] shape: (P, 4) = [CfVecX, CfVecY, CfVecZ, Cp]
    """
    pred    = result["pred"]
    normals = result["normals"]
    area_m2 = result["area_m2"]

    CfVecX, CfVecZ = pred[:, 0], pred[:, 2]
    Cp = pred[:, 3]
    nx, nz = normals[:, 0], normals[:, 2]

    CFx = float(np.sum((-Cp * nx + CfVecX) * area_m2) / S_ref_m2)
    CFz = float(np.sum((-Cp * nz + CfVecZ) * area_m2) / S_ref_m2)

    ca, sa = math.cos(alpha_rad), math.sin(alpha_rad)
    CL = CFz * ca - CFx * sa
    CD = CFz * sa + CFx * ca
    return {"CL": CL, "CD": CD, "CFx": CFx, "CFz": CFz}


# ── rendering ──────────────────────────────────────────────────────────────────

def _render_field(mesh, scalar_data, out_path, title, cmap, clim, view):
    try:
        import pyvista as pv
        pv.OFF_SCREEN = True
        pl = pv.Plotter(off_screen=True, window_size=[1920, 1080])
        pl.set_background("white")
        m = mesh.copy()
        m.point_data[title] = scalar_data
        pl.add_mesh(m, scalars=title, cmap=cmap, clim=clim, smooth_shading=True,
                    show_edges=False,
                    scalar_bar_args={"title": title, "n_labels": 9,
                                     "position_x": 0.80, "width": 0.14,
                                     "color": "black"})
        if view == "top":
            pl.view_xy(); pl.camera.zoom(1.3)
        else:
            pl.camera_position = [(0.5, -1.6, 0.5), (0.5, 0.0, 0.0), (0, 0, 1)]
        pl.add_axes(color="black")
        pl.screenshot(out_path, transparent_background=False)
        pl.close()
    except Exception as e:
        print(f"[CCA env] render error ({title}/{view}): {e}")


def _save_sol_images(mesh, result: dict, sol_dir: str) -> list:
    os.makedirs(sol_dir, exist_ok=True)
    pred = result["pred"]
    Cp   = pred[:, 3]
    CfX  = pred[:, 0]

    cp_clim  = (float(np.percentile(Cp, 2)), float(np.percentile(Cp, 98)))
    cfx_lim  = float(np.percentile(np.abs(CfX), 98))
    cfx_clim = (-cfx_lim, cfx_lim)

    images = []
    for data, title, cmap, clim in [
        (Cp,  "Cp",  "coolwarm", cp_clim),
        (CfX, "Cfx", "seismic",  cfx_clim),
    ]:
        for view in ["iso", "top"]:
            path = os.path.join(sol_dir, f"{title}_{view}.png")
            _render_field(mesh, data, path, title, cmap, clim, view)
            if os.path.exists(path):
                images.append(path)
    return images


# ── environment class ─────────────────────────────────────────────────────────

class CCADroneEnvironment(BaseEnvironment):
    """Transolver surrogate for CCA Drone aerodynamics."""

    def __init__(self, reward: BaseReward, save_fields: bool = False,
                 render_images: bool = False, **kwargs):
        self.reward       = reward
        self.save_fields  = save_fields
        self.render_images = render_images

    @staticmethod
    def add_args(parser):
        parser.add_argument("--save_fields",    action="store_true", default=False)
        parser.add_argument("--render_images",  action="store_true", default=False)

    def _run_sim(self, design_path: str, case_dir: str) -> dict:
        """
        Run nTop mesh generation + Transolver inference for one design/condition.

        design_path : path to a JSON with 16 geo params + (optional) flight params.
        case_dir    : directory where mesh cache and images are stored.
        """
        from .ntop_utils.ntop_mesh_generator import generate_mesh
        from .design_actions import GEO_KEYS, DEFAULT_FLIGHT as _DF, naca_from_index

        os.makedirs(case_dir, exist_ok=True)
        with open(design_path) as f:
            params = json.load(f)

        # ── geometry parameters (16 values, ordered; surrogate expects the 4-digit NACA code) ──
        geo_params = [float(naca_from_index(params[k])) if k == "naca_code" else float(params[k])
                      for k in GEO_KEYS]

        # ── mesh (cached by geometry key) ──────────────────────────────────
        geom_key = tuple(geo_params)
        if geom_key not in _mesh_cache:
            mesh_cache_dir = os.path.join(case_dir, "mesh")
            _mesh_cache[geom_key] = generate_mesh(params, cache_dir=mesh_cache_dir)
        mesh = _mesh_cache[geom_key]

        # ── flight conditions ──────────────────────────────────────────────
        V         = float(params.get("velocity_magnitude", _DF["velocity_magnitude"]))
        alpha_deg = float(params.get("alpha",              _DF["alpha"]))
        alt       = float(params.get("altitude_m",         _DF["altitude_m"]))

        rho, a, mu = _isa(alt)
        M   = V / a
        x_min = float(np.array(mesh.points, dtype=np.float32)[:, 0].min())
        x_max = float(np.array(mesh.points, dtype=np.float32)[:, 0].max())
        ref_length_m = max(x_max - x_min, 1.0) / 1000.0
        Re = rho * V * ref_length_m / mu
        flow = np.array([math.log10(Re), M, alpha_deg], dtype=np.float32)

        # ── surrogate inference ────────────────────────────────────────────
        result = _run_surrogate(mesh, geo_params, flow)

        # ── integration (S_ref=1.0 matches dataset normalisation) ──────────
        alpha_rad = math.radians(alpha_deg)
        coefs = _integrate_cl_cd(result, alpha_rad, S_ref_m2=1.0)

        CL  = coefs["CL"]
        CD  = coefs["CD"]
        L_D = CL / CD if abs(CD) > 1e-12 else 0.0

        # ── optional image saving ──────────────────────────────────────────
        save_dir = os.path.join(case_dir, "save")
        sol_dir  = os.path.join(save_dir, "sol")
        images = []
        if self.render_images:
            images = _save_sol_images(mesh, result, sol_dir)

        if self.save_fields:
            os.makedirs(save_dir, exist_ok=True)
            np.savez(os.path.join(save_dir, "fields.npz"),
                     pred=result["pred"], normals=result["normals"],
                     area_m2=result["area_m2"])

        return {
            "CL":        CL,
            "CD":        CD,
            "L_D":       L_D,
            "CFx":       coefs["CFx"],
            "CFz":       coefs["CFz"],
            "alpha_deg": alpha_deg,
            "S_real_m2": 1.0,
            "Re":        Re,
            "Mach":      M,
            "save_dir":  save_dir,
            "images":    images,
        }

    def simulate(self, design_path: str, case_dir: str, **kwargs) -> tuple:
        os.makedirs(case_dir, exist_ok=True)
        return self.reward.evaluate(self._run_sim, design_path, case_dir)

    def write_design(self, x, output_dir: str, name: str) -> str:
        from .design_actions import GEO_KEYS, DEFAULT_FLIGHT, save_design_json
        os.makedirs(output_dir, exist_ok=True)
        params = {k: float(x[i]) for i, k in enumerate(GEO_KEYS)}
        params.update(DEFAULT_FLIGHT)
        params["name"] = name
        path = os.path.join(output_dir, f"{name}.json")
        return save_design_json(path, params)

    def read_design(self, design_path: str):
        from .design_actions import GEO_KEYS
        with open(design_path) as f:
            params = json.load(f)
        return np.array([float(params[k]) for k in GEO_KEYS])

    def get_param_bounds(self):
        from .design_actions import GEO_KEYS, PARAM_BOUNDS
        lb = np.array([PARAM_BOUNDS[k][0] for k in GEO_KEYS])
        ub = np.array([PARAM_BOUNDS[k][1] for k in GEO_KEYS])
        return lb, ub

    def get_named_param_bounds(self):
        from .design_actions import PARAM_BOUNDS
        return dict(PARAM_BOUNDS)

    def build_context_entry(self, db_entry) -> dict:
        json_path = db_entry[0]
        with open(json_path) as f:
            d = json.load(f)

        from .design_actions import GEO_KEYS, FLIGHT_KEYS
        params = {k: d.get(k) for k in GEO_KEYS}
        for k in FLIGHT_KEYS:
            params[k] = d.get(k)

        results = db_entry[3] if len(db_entry) > 3 else {}
        images_list = results.get("images", []) if isinstance(results, dict) else []
        feedback    = results.get("feedback", "") if isinstance(results, dict) else ""
        parent_images = [p for p in images_list
                         if isinstance(p, str) and os.path.exists(p)]

        return {
            "params":   params,
            "reward":   db_entry[2],
            "ranking":  db_entry[1],
            "feedback": feedback,
            "images":   parent_images,
        }

    def get_prompt_blocks(self) -> dict:
        reward_pb = self.reward.get_prompt_blocks()
        if reward_pb is not None:
            return reward_pb
        return {
            "format_context":               prompt_blocks.format_context,
            "format_response_instructions": prompt_blocks.format_response_instructions,
            "CONTEXT_FORMAT":               prompt_blocks.CONTEXT_FORMAT,
            "DESIGN_ENTRY":                 prompt_blocks.DESIGN_ENTRY,
            "RESPONSE_FORMAT":              prompt_blocks.RESPONSE_FORMAT,
        }

    def run_llm_action(self, action, context_entries, output_dir, name,
                       debug_dir=None, parent_path=None, scratchpad=""):
        from . import agent
        pb = self.get_prompt_blocks()
        agent.set_env_format_context(pb["format_context"])
        return agent.run_llm_action_cca(
            action, context_entries, output_dir, name=name, debug_dir=debug_dir)

    def sample_gaussian(self, mean_params: dict, output_dir: str, name: str,
                        std_scale: float = 1.0) -> str:
        from .design_actions import gaussian_cca
        return gaussian_cca(params=mean_params, out_dir=output_dir, name=name,
                             std_scale=std_scale)

    def set_llm_backend(self, backend, image_analyzer=None):
        from . import agent
        agent.set_llm_backend(backend, image_analyzer)

    def set_designer_model(self, name: str):
        from . import agent
        agent.set_designer_model(name)

    def get_results_csv_columns(self):
        return ["CL", "CD", "L_D", "alpha_deg", "S_real_m2"]

    def get_results_csv_row(self, metrics):
        return [
            f"{metrics.get('CL',        0.0):.6f}",
            f"{metrics.get('CD',        0.0):.6f}",
            f"{metrics.get('L_D',       0.0):.4f}",
            f"{metrics.get('alpha_deg', 0.0):.4f}",
            f"{metrics.get('S_real_m2', 1.0):.6f}",
        ]
