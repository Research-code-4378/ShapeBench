"""Train STANet: a Transolver mapping (VLM surface points, local normals, design variables, flight
condition) to global [CL, CDi]. Per-point Transolver outputs are mean-pooled over the surface.

Input CSV is produced by generate_dataset.py; only rows with status == 'ok' are used. Surface points
and normals are the SUAVE VLM panel control points of each design (sta_vlm.surface_points).
"""

import argparse
import csv
import json
import os
import sys
from multiprocessing import Pool
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn

ENV_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO_ROOT = os.path.dirname(os.path.dirname(ENV_DIR))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, os.path.join(REPO_ROOT, 'environments', 'BlendedNet', 'model'))

from Transolver import Model as Transolver  # noqa: E402
from environments.STA.design_actions import DESIGN_KEYS  # noqa: E402
from environments.STA.sta_vlm import FUSELAGE, surface_points  # noqa: E402
from environments.STA.surrogate.generate_dataset import INPUT_KEYS  # noqa: E402

TARGETS = ['CL', 'CDi']


def load_rows(path):
    with open(path) as f:
        rows = [r for r in csv.DictReader(f) if r['status'] == 'ok']
    rows.sort(key=lambda r: int(r['idx']))
    inputs = np.array([[float(r[k]) for k in INPUT_KEYS] for r in rows], dtype=np.float32)
    targets = np.array([[float(r[k]) for k in TARGETS] for r in rows], dtype=np.float32)
    return inputs, targets


def _geometry(job):
    x, n_points, seed = job
    design = {k: (int(v) if k.startswith('if_') else float(v)) for k, v in zip(DESIGN_KEYS, x)}
    pts, normals = surface_points(design)
    idx = np.random.RandomState(seed).choice(len(pts), n_points, replace=len(pts) < n_points)
    return pts[idx] / FUSELAGE['length'], normals[idx]


class STANet(nn.Module):
    def __init__(self, n_global, n_hidden, n_layers, n_heads, slice_num):
        super().__init__()
        self.backbone = Transolver(SimpleNamespace(
            fun_dim=n_global + 3, space_dim=3, out_dim=len(TARGETS), n_hidden=n_hidden, n_layers=n_layers,
            n_heads=n_heads, act='gelu', mlp_ratio=2, slice_num=slice_num, ref=8, dropout=0.0,
            geotype='unstructured', unified_pos=False, time_input=False, shapelist=None))

    def forward(self, pos, normals, glob):
        fx = torch.cat([glob[:, None, :].expand(-1, pos.shape[1], -1), normals], dim=-1)
        return self.backbone(pos, fx).mean(dim=1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=str, required=True, help='CSV from generate_dataset.py')
    p.add_argument('--out-dir', type=str, required=True)
    p.add_argument('--n-points', type=int, default=2048)
    p.add_argument('--val-frac', type=float, default=0.1)
    p.add_argument('--epochs', type=int, default=200)
    p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--n-hidden', type=int, default=128)
    p.add_argument('--n-layers', type=int, default=4)
    p.add_argument('--n-heads', type=int, default=8)
    p.add_argument('--slice-num', type=int, default=32)
    p.add_argument('--workers', type=int, default=os.cpu_count())
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--device', type=str, default='cuda', help='torch device: cuda, mps or cpu')
    args = p.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)

    inputs, targets = load_rows(args.data)
    with Pool(args.workers) as pool:
        geo = pool.map(_geometry, [(x[:len(DESIGN_KEYS)], args.n_points, args.seed) for x in inputs])
    pos = torch.from_numpy(np.stack([g[0] for g in geo]))
    normals = torch.from_numpy(np.stack([g[1] for g in geo]))
    print(f'{len(inputs)} valid samples, {args.n_points} surface points each, device={device}')

    perm = np.random.RandomState(args.seed).permutation(len(inputs))
    n_val = max(1, int(round(args.val_frac * len(inputs))))
    val_idx, train_idx = perm[:n_val], perm[n_val:]
    norm = {'x_mean': inputs[train_idx].mean(0), 'x_std': inputs[train_idx].std(0) + 1e-8,
            'y_mean': targets[train_idx].mean(0), 'y_std': targets[train_idx].std(0) + 1e-8}
    glob = torch.from_numpy((inputs - norm['x_mean']) / norm['x_std'])
    y = torch.from_numpy((targets - norm['y_mean']) / norm['y_std'])

    model = STANet(len(INPUT_KEYS), args.n_hidden, args.n_layers, args.n_heads, args.slice_num).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    def run(idx, train):
        model.train(train)
        total = 0.0
        preds = []
        order = np.random.permutation(idx) if train else idx
        for s in range(0, len(order), args.batch_size):
            b = torch.from_numpy(order[s:s + args.batch_size])
            with torch.set_grad_enabled(train):
                out = model(pos[b].to(device), normals[b].to(device), glob[b].to(device))
                loss = nn.functional.mse_loss(out, y[b].to(device))
            if train:
                opt.zero_grad()
                loss.backward()
                opt.step()
            total += loss.item() * len(b)
            preds.append(out.detach().cpu().numpy())
        return total / len(idx), np.concatenate(preds)

    best = float('inf')
    for epoch in range(1, args.epochs + 1):
        train_loss, _ = run(train_idx, True)
        val_loss, val_pred = run(val_idx, False)
        sched.step()
        if val_loss < best:
            best = val_loss
            torch.save(model.state_dict(), os.path.join(args.out_dir, 'stanet_best.pt'))
            pred = val_pred * norm['y_std'] + norm['y_mean']
            true = targets[val_idx]
            rel = np.abs(pred - true) / np.abs(true)
            ld_rel = np.abs(pred[:, 0] / pred[:, 1] - true[:, 0] / true[:, 1]) / np.abs(true[:, 0] / true[:, 1])
            metrics = {'epoch': epoch, 'val_mse_norm': val_loss,
                       **{f'val_median_rel_err_{t}': float(np.median(rel[:, i])) for i, t in enumerate(TARGETS)},
                       'val_median_rel_err_LtoD': float(np.median(ld_rel))}
        print(f'epoch {epoch:4d}  train {train_loss:.4e}  val {val_loss:.4e}  best {best:.4e}')

    np.savez(os.path.join(args.out_dir, 'norm_stats.npz'), **norm)
    with open(os.path.join(args.out_dir, 'train_summary.json'), 'w') as f:
        json.dump({'args': vars(args), 'input_keys': INPUT_KEYS, 'targets': TARGETS,
                   'n_train': len(train_idx), 'n_val': len(val_idx), 'best': metrics}, f, indent=2)
    print(json.dumps(metrics, indent=2))


if __name__ == '__main__':
    main()
