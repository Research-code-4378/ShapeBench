# Best Rewards

Best reward results collected across all environments.

## Environment Notes

| Environment | Notes |
|---|---|
| Superwing * | Cases run for a set wall time. Due to the high-dimensional parameter space, medians are not completely converged but represent the best overall design within the compute budget. |
| SuperSonic_Transport_aircraft * | VLM run for 80 iterations to benchmark method comparison while reducing exploitation of the VLM model. |
| BlendedNet | |
| Ceras | |
| DrivaerStar | |
| NeuralFoil | |
| VortexNet | |

`*` Non-standard run conditions — see notes above.

## Layout

```
best_rewards/
├── <Environment>/<task>/<method>/best_reward.json   # best reward per (task, method); inputs to all statistics
├── analyze_rankings.py                              # rank tables + cross-environment Spearman ρ
├── analyze_standard_stats.py                        # Friedman, Nemenyi, Wilcoxon, optimality gap, performance profiles, Spearman ρ
└── analysis/                                        # CSV outputs of the two scripts above (regenerated, do not edit)
```

## Reproducing the statistics

Both scripts read every `best_reward.json` / `best_result.json` under this folder (102 tasks, 7 environments) and need only `numpy`, `pandas` and `scipy`:

```bash
cd best_rewards
python analyze_rankings.py         # writes analysis/table1-7_*.csv
python analyze_standard_stats.py   # writes analysis/stat1-8_*.csv
```

Spearman ρ: for each environment, a method family's score is its min-max normalized best reward averaged over that environment's tasks; ρ is computed for every environment pair sharing ≥3 families and averaged.

| Statistic | Value | Source |
|---|---|---|
| Tasks / environments | 102 / 7 | both scripts |
| Mean cross-environment Spearman ρ | 0.090 (21 pairs, 11 with ρ < 0.3) | `analysis/table5_spearman_corr.csv`, `analysis/stat8_cross_env_spearman.csv` |
| Most #1 finishes | BO, 31/102 | `analysis/table1_family_summary.csv` |
| Friedman test | χ²_F = 25.6, p = 3.9e-5 (5 methods, 69 tasks run by all 5) | `analyze_standard_stats.py` output |
