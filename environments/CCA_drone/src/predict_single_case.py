#!/usr/bin/env python3
"""
CCA Drone surrogate inference — single case (full mesh).

Given a case directory (szplt surface mesh + param JSON + geo JSON),
predicts CL/CD for every flow condition and compares against forces_summary.json.

Usage:
    python predict_single_case.py \
        --case_dir /path/to/case_2276 \
        --geo_json  design_parameter_sample_2276.json

Requires: pytecio + torch
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

# ── paths ──────────────────────────────────────────────────────────────────────
_SRC_DIR   = Path(__file__).parent
_ENV_DIR   = _SRC_DIR.parent
_MODEL_DIR = _ENV_DIR / "model"
_CKPT      = _MODEL_DIR / "cca_drone_Transolver.pt"
_NORM      = _MODEL_DIR / "norm_stats.pt"
sys.path.insert(0, str(_MODEL_DIR))
from Transolver import Model as Transolver

# ── ISA ───────────────────────────────────────────────────────────────────────
_GAMMA=1.4; _R=287.058; _T0=288.15; _P0=101325.; _L0=-0.0065
_G0=9.80665; _MU_REF=1.716e-5; _T_REF=273.15; _S=110.4

def _isa(alt):
    T   = _T0 + _L0 * alt
    P   = _P0 * (T / _T0) ** (-_G0 / (_L0 * _R))
    rho = P / (_R * T)
    a   = float(np.sqrt(_GAMMA * _R * T))
    mu  = _MU_REF * (T / _T_REF) ** 1.5 * (_T_REF + _S) / (T + _S)
    return rho, a, mu

def load_geo_params(path):
    with open(path) as f:
        raw = json.load(f)
    params = []
    for inp in raw["inputs"]:
        val = inp["value"]
        if isinstance(val, list):    params.append(float(val[0]))
        elif isinstance(val, str):   params.append(float(int(val)))
        else:                        params.append(float(val))
    return np.array(params, dtype=np.float32)

def load_flow(param_path, ref_length_m):
    with open(param_path) as f:
        p = json.load(f)
    V = float(p["velocity_magnitude"]); alpha_deg = float(p["alpha"]); alt = float(p["altitude_m"])
    rho, a, mu = _isa(alt)
    M  = V / a; Re = rho * V * ref_length_m / mu
    return np.array([np.log10(Re), M, alpha_deg], dtype=np.float32), math.radians(alpha_deg)

def compute_normals_and_areas(x, y, z, tri):
    pts = np.stack([x, y, z], axis=1)
    v0, v1, v2 = pts[tri[:,0]], pts[tri[:,1]], pts[tri[:,2]]
    fn       = np.cross(v1 - v0, v2 - v0)
    tri_area = np.linalg.norm(fn, axis=1) / 2.0
    N        = len(x)
    va       = np.zeros(N, dtype=np.float64)
    vn       = np.zeros((N, 3), dtype=np.float64)
    for col in range(3):
        np.add.at(va, tri[:, col], tri_area / 3.0)
        np.add.at(vn, tri[:, col], fn)
    area_m2  = (va * 1e-6).astype(np.float32)
    wetted   = float(np.sum(tri_area) * 1e-6)
    norm_len = np.linalg.norm(vn, axis=1, keepdims=True)
    np.maximum(norm_len, 1e-12, out=norm_len)
    vn /= norm_len
    return vn.astype(np.float32), area_m2, wetted

def integrate_cl_cd(fields, normals, area_m2, alpha_rad, S_ref=1.0, wetted_area_m2=None):
    """Full mesh if wetted_area_m2 is None (no scale factor); sampled otherwise."""
    scale = 1.0 if wetted_area_m2 is None else wetted_area_m2 / area_m2.sum()
    CfVecX, CfVecZ = fields[:,0], fields[:,2]
    Cp   = fields[:,3]
    nx, nz = normals[:,0], normals[:,2]
    CFx  = scale / S_ref * np.sum((-Cp * nx + CfVecX) * area_m2)
    CFz  = scale / S_ref * np.sum((-Cp * nz + CfVecZ) * area_m2)
    ca, sa = math.cos(alpha_rad), math.sin(alpha_rad)
    return CFz * ca - CFx * sa, CFz * sa + CFx * ca, CFx, CFz

def load_normalizer():
    """Load cached norm stats (mfx, sfx, my, sy). Raises if missing."""
    if not _NORM.exists():
        raise FileNotFoundError(
            f"{_NORM} not found.\n"
            "Copy it from data_set_v1/processed_v2/norm_stats.pt "
            "(run predict_single_case.py once from the training machine to generate it).")
    stats = torch.load(_NORM, map_location="cpu")
    n = stats.get("fx_mean", stats.get("mfx"))
    return (
        stats.get("mfx", stats.get("fx_mean")),
        stats.get("sfx", stats.get("fx_std")),
        stats.get("my",  stats.get("y_mean")),
        stats.get("sy",  stats.get("y_std")),
    )

def load_model(device):
    class _Args:
        space_dim=3; fun_dim=22; out_dim=4; n_hidden=256; n_head=8; n_heads=8
        mlp_ratio=2; n_layers=8; slice_num=64; ref=8; unified_pos=0
        time_input=False; dropout=0.0; shapelist=None; act="gelu"; geotype="unstructured"
    model = Transolver(_Args()).to(device)
    ckpt  = torch.load(_CKPT, map_location=device)
    state = ckpt.get("model_state_dict", ckpt)
    state = {k.replace("module.", ""): v for k, v in state.items()}
    model.load_state_dict(state)
    model.eval()
    return model

def predict_condition(case_dir, suffix, geo_params, model, mfx, sfx, my, sy, device, n_pts=None, seed=42):
    """Run model on one (case_dir, results_suffix) pair.
    n_pts=None → full mesh (no scale factor).
    """
    import pytecio
    param_path  = case_dir / (f"param_{suffix}.json" if suffix else "params.json")
    result_dir  = case_dir / (f"results_{suffix}" if suffix else "results")
    if not param_path.exists() or not result_dir.exists():
        return None
    alpha_dirs = [d for d in result_dir.iterdir() if d.name.startswith("alpha_")]
    if not alpha_dirs:
        return None
    alpha_dir = alpha_dirs[0]
    szplt = alpha_dir / "surfaces" / "surface_farfield_body.szplt"
    if not szplt.exists():
        return None

    data   = pytecio.read(str(szplt))
    zone   = data["farfield_body"]
    x      = zone["x"].astype(np.float32)
    y_c    = zone["y"].astype(np.float32)
    z_c    = zone["z"].astype(np.float32)
    CfVecX = zone["CfVecX"].astype(np.float32)
    CfVecY = zone["CfVecY"].astype(np.float32)
    CfVecZ = zone["CfVecZ"].astype(np.float32)
    Cp     = zone["Cp"].astype(np.float32)
    conn   = (zone.Elements[:, :3] - 1).astype(np.int32)

    normals, area_m2, wetted = compute_normals_and_areas(x, y_c, z_c, conn)
    x_min, x_max = float(x.min()), float(x.max())
    scale_mm  = max(x_max - x_min, 1.0)
    ref_len_m = scale_mm / 1000.0
    flow, alpha_rad = load_flow(param_path, ref_len_m)

    N = len(x)
    full_mesh = (n_pts is None) or (n_pts >= N)
    if full_mesh:
        idx = np.arange(N); wetted_arg = None
    else:
        rng = np.random.default_rng(seed); idx = rng.choice(N, min(n_pts, N), replace=False)
        wetted_arg = wetted

    xn  = (x[idx] - x_min) / scale_mm
    yn  = y_c[idx] / scale_mm
    zn  = z_c[idx] / scale_mm
    pos = np.stack([xn, yn, zn], axis=1).astype(np.float32)
    geo_b  = np.broadcast_to(geo_params[None], (len(idx), 16)).copy()
    flow_b = np.broadcast_to(flow[None],       (len(idx),  3)).copy()
    nrm    = normals[idx]
    fx_np  = np.concatenate([geo_b, flow_b, nrm], axis=1).astype(np.float32)
    gt_np  = np.stack([CfVecX[idx], CfVecY[idx], CfVecZ[idx], Cp[idx]], axis=1)

    fx_t  = torch.tensor(fx_np).unsqueeze(0).to(device)
    pos_t = torch.tensor(pos).unsqueeze(0).to(device)
    fx_n  = (fx_t - mfx.to(device)) / sfx.to(device)
    with torch.no_grad():
        out_n = model(pos_t, fx_n).squeeze(0)
    pred_np = (out_n * sy.to(device) + my.to(device)).cpu().numpy()

    fsum = alpha_dir / "forces_summary.json"
    gt_cl = gt_cd = None
    if fsum.exists():
        fc = json.loads(fsum.read_text())["force_coefficients"]
        gt_cl, gt_cd = float(fc["CL"]), float(fc["CD"])

    return {
        "suffix": suffix or "results", "alpha_dir": alpha_dir,
        "alpha_rad": alpha_rad, "alpha_deg": math.degrees(alpha_rad),
        "pred": pred_np, "gt": gt_np, "normals": nrm, "area_m2": area_m2[idx],
        "wetted_area_m2": wetted_arg, "n_total": N, "n_used": len(idx),
        "full_mesh": full_mesh, "gt_cl": gt_cl, "gt_cd": gt_cd,
    }

def main():
    parser = argparse.ArgumentParser(description="CCA Drone surrogate inference")
    parser.add_argument("--case_dir", required=True, type=Path)
    parser.add_argument("--geo_json", required=True,
                        help="Filename (or absolute path) of design_parameter_sample_K.json")
    parser.add_argument("--n_pts", type=int, default=None,
                        help="Points to subsample (default: None = full mesh)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    case_dir = args.case_dir.resolve()
    geo_file = (case_dir / args.geo_json if not Path(args.geo_json).is_absolute()
                else Path(args.geo_json))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[device] {device}", flush=True)

    geo_params = load_geo_params(geo_file)
    print(f"[geo] {len(geo_params)} params from {geo_file.name}", flush=True)

    mfx, sfx, my, sy = load_normalizer()
    model = load_model(device)
    print(f"[model] loaded {_CKPT.name}", flush=True)

    suffixes = [""]
    for rd in sorted(case_dir.iterdir()):
        if rd.name.startswith("results_") and rd.is_dir():
            suffixes.append(rd.name.split("results_")[1])

    mode_str = "full mesh" if args.n_pts is None else f"{args.n_pts} sampled pts"
    print(f"\n[case] {case_dir.name}  —  {len(suffixes)} condition(s)  [{mode_str}]")
    print(f"{'Condition':<14} {'alpha':>7} {'Npts':>8} {'CL_pred':>9} {'CL_gt':>9} "
          f"{'CD_pred':>9} {'CD_gt':>9}")
    print("—" * 70)

    cl_preds, cl_trues, cd_preds, cd_trues = [], [], [], []
    first_result = None

    for sfx_str in suffixes:
        result = predict_condition(case_dir, sfx_str, geo_params, model, mfx, sfx, my, sy,
                                   device, args.n_pts, args.seed)
        if result is None:
            print(f"  {('results_'+sfx_str) if sfx_str else 'results':<12}  SKIPPED")
            continue
        if first_result is None:
            first_result = result

        CL_pred, CD_pred, _, _ = integrate_cl_cd(
            result["pred"], result["normals"], result["area_m2"], result["alpha_rad"],
            wetted_area_m2=result["wetted_area_m2"])

        gt_cl, gt_cd = result["gt_cl"], result["gt_cd"]
        if gt_cl is not None:
            cl_preds.append(CL_pred); cl_trues.append(gt_cl)
            cd_preds.append(CD_pred); cd_trues.append(gt_cd)

        label = f"results_{sfx_str}" if sfx_str else "results"
        cl_s  = f"{gt_cl:>9.4f}" if gt_cl is not None else f"{'N/A':>9}"
        cd_s  = f"{gt_cd:>9.4f}" if gt_cd is not None else f"{'N/A':>9}"
        print(f"  {label:<12}  {result['alpha_deg']:>7.3f} {result['n_used']:>8} "
              f"{CL_pred:>9.4f} {cl_s} {CD_pred:>9.4f} {cd_s}")

    print("—" * 70)
    if cl_trues:
        cl_p = np.array(cl_preds); cl_t = np.array(cl_trues)
        cd_p = np.array(cd_preds); cd_t = np.array(cd_trues)
        def r2(gt, pr):
            ss = np.sum((gt - pr) ** 2); tot = np.sum((gt - gt.mean()) ** 2)
            return 1 - ss / (tot + 1e-30)
        print(f"\nCL:  mean|Δ|={np.mean(np.abs(cl_p-cl_t)):.4f}  max={np.max(np.abs(cl_p-cl_t)):.4f}  R²={r2(cl_t,cl_p):.4f}")
        print(f"CD:  mean|Δ|={np.mean(np.abs(cd_p-cd_t)):.4f}  max={np.max(np.abs(cd_p-cd_t)):.4f}  R²={r2(cd_t,cd_p):.4f}")

    if first_result:
        pred, gt = first_result["pred"], first_result["gt"]
        labels = ["CfVecX", "CfVecY", "CfVecZ", "Cp"]
        print(f"\nPointwise field MSE on first condition ({first_result['alpha_deg']:.2f}°) [{first_result['n_used']} pts]:")
        for i, lbl in enumerate(labels):
            mse = float(np.mean((pred[:,i] - gt[:,i]) ** 2))
            rel = float(np.mean(np.abs(pred[:,i]-gt[:,i])) / (np.mean(np.abs(gt[:,i])) + 1e-10) * 100)
            print(f"  {lbl:<10} MSE={mse:.4e}   RelL1={rel:.2f}%")

if __name__ == "__main__":
    main()
