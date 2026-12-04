"""Train CERASNet: 4-layer MLP, 10 encoded design variables -> 6 FAST-OAD outputs.

    python -m environments.CERAS.surrogate.train_cerasnet \
        --data environments/CERAS/surrogate/data/dataset.csv --out_dir environments/CERAS/surrogate/model

Uses successful MDA rows only, a seeded 80/20 train/test split, and z-score normalisation
fitted on the training split. Reports per-output test RMSE, MAE, nRMSE = RMSE / (max - min)
of the test targets, and Pearson r.
"""
import os
import json
import argparse

import numpy as np
import pandas as pd
import torch
from torch import nn

from environments.CERAS.design_actions import KEYS
from environments.CERAS.mda import OUTPUT_VARS

OUTPUTS = list(OUTPUT_VARS)


def cerasnet(n_in: int, n_out: int, hidden: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(n_in, hidden), nn.ReLU(),
        nn.Linear(hidden, hidden), nn.ReLU(),
        nn.Linear(hidden, hidden), nn.ReLU(),
        nn.Linear(hidden, n_out),
    )


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    out = {}
    for j, name in enumerate(OUTPUTS):
        t, p = y_true[:, j], y_pred[:, j]
        rmse = float(np.sqrt(np.mean((p - t) ** 2)))
        out[name] = {'RMSE': rmse, 'MAE': float(np.mean(np.abs(p - t))),
                     'nRMSE': rmse / float(t.max() - t.min()), 'r': float(np.corrcoef(t, p)[0, 1])}
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data', required=True)
    p.add_argument('--out_dir', required=True)
    p.add_argument('--hidden', type=int, default=128)
    p.add_argument('--epochs', type=int, default=2000)
    p.add_argument('--batch_size', type=int, default=64)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--seed', type=int, default=0)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    df = pd.read_csv(args.data)
    df = df[df['success']]
    x, y = df[KEYS].to_numpy(np.float32), df[OUTPUTS].to_numpy(np.float32)

    perm = np.random.default_rng(args.seed).permutation(len(df))
    n_train = int(0.8 * len(df))
    tr, te = perm[:n_train], perm[n_train:]
    x_mu, x_sd = x[tr].mean(0), x[tr].std(0) + 1e-8
    y_mu, y_sd = y[tr].mean(0), y[tr].std(0) + 1e-8
    xn, yn = torch.from_numpy((x - x_mu) / x_sd), torch.from_numpy((y - y_mu) / y_sd)

    model = cerasnet(len(KEYS), len(OUTPUTS), args.hidden)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.MSELoss()
    for epoch in range(args.epochs):
        model.train()
        for b in torch.randperm(n_train).split(args.batch_size):
            idx = tr[b.numpy()]
            opt.zero_grad()
            loss = loss_fn(model(xn[idx]), yn[idx])
            loss.backward()
            opt.step()
        if (epoch + 1) % max(1, args.epochs // 10) == 0:
            model.eval()
            with torch.no_grad():
                test_loss = loss_fn(model(xn[te]), yn[te]).item()
            print(f'epoch {epoch + 1:5d}  train_mse={loss.item():.5f}  test_mse={test_loss:.5f}')

    model.eval()
    with torch.no_grad():
        y_pred = model(xn[te]).numpy() * y_sd + y_mu
    results = metrics(y[te], y_pred)
    print(f"\nTest metrics ({len(te)} test / {n_train} train of {len(df)} successful MDAs)")
    print(f"{'output':15s} {'RMSE':>12s} {'MAE':>12s} {'nRMSE':>8s} {'r':>8s}")
    for name, m in results.items():
        print(f"{name:15s} {m['RMSE']:12.5g} {m['MAE']:12.5g} {m['nRMSE']:8.4f} {m['r']:8.4f}")

    os.makedirs(args.out_dir, exist_ok=True)
    torch.save({'state_dict': model.state_dict(), 'hidden': args.hidden, 'inputs': KEYS, 'outputs': OUTPUTS,
                'x_mu': x_mu, 'x_sd': x_sd, 'y_mu': y_mu, 'y_sd': y_sd},
               os.path.join(args.out_dir, 'cerasnet.pt'))
    with open(os.path.join(args.out_dir, 'test_metrics.json'), 'w') as f:
        json.dump({'n_train': n_train, 'n_test': len(te), 'metrics': results, 'args': vars(args)}, f, indent=2)


if __name__ == '__main__':
    main()
