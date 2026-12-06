# Frameworks

`run_benchmark.py` loads `frameworks/<name>/run.py` (the folder needs `__init__.py`
and `run.py`), calls `add_args(parser)`, then `run(environment, args, output_dir)`.
The resolved arguments are saved to `<output_dir>/run_config.json`.

```
run_benchmark.py --framework <name> --environment <env> --reward <reward> --output-dir <dir>
        │
        ▼
frameworks/<name>/run.py ── env.write_design / env.simulate / env.run_llm_action ──▶ environments/<env>/
```

| Framework | Type | Notes |
|-----------|------|-------|
| `ShapeEvolve` | LLM (main method) | This folder; described below |
| `openevolve_adapter` | LLM baseline | Adapter for [OpenEvolve](https://github.com/codelion/openevolve); see its README |
| `shinka_adapter` | LLM baseline | Adapter for [ShinkaEvolve](https://github.com/SakanaAI/ShinkaEvolve); see its README |
| `GA` / `GA_parallel` | Classical | Particle swarm optimization |
| `BO`, `BO_torch`, `BO_torch_approx` | Classical | Gaussian-process Bayesian optimization |
| `cmaes` | Classical | CMA-ES (`cma` package) |
| `lbfgsb` | Classical | L-BFGS-B with box constraints |

Every framework writes `results.csv` (`iteration, particle, sample, design, reward,
best_reward` + environment columns) and one `iter_XXXXX/` (or design) folder per evaluation.

## Environment contract (`environments/base.py`)

| Method | Returns | Used by |
|--------|---------|---------|
| `get_param_bounds()` | `(lb, ub)` arrays | all |
| `write_design(x, output_dir, name)` | design JSON path | classical, adapters, ShapeEvolve sampler |
| `simulate(design_path, case_dir)` | `(reward, results)`, `results['metrics']` | all |
| `get_results_csv_columns()` / `get_results_csv_row(metrics)` | CSV columns / row | all |
| `run_llm_action(action, context, output_dir, name, ...)` | design JSON path | ShapeEvolve |
| `build_context_entry(db_entry)`, `get_prompt_blocks()` | prompt context | ShapeEvolve |
| `get_named_param_bounds()` | `{name: (lo, hi)}` | ShapeEvolve sampler |

## ShapeEvolve

Island-model LLM evolution in which each iteration combines an LLM designer with an
LLM-written mini-optimizer:

1. Sample a parent and `--inspirations` designs from the island database (power-law rank bias, `--pw_alpha`).
2. The designer LLM (`env.run_llm_action`, environment `agent.py`) proposes a center design, which is simulated.
3. `SamplerAgent` (`sampler_agent.py`) writes `optimize(center, evaluate, budget, bounds, rng, history)`,
   where `evaluate(params)` is a live surrogate call, and runs it for up to `--batch_size` evaluations.
   `--hybrid` adds Gaussian offspring around the center.
4. `ReflectionAgent` (`reflection.py`, prompts in `prompts/<env>/`) updates a scratchpad that is fed back to the designer.
5. Islands exchange designs every `--migration_interval` iterations.

```
--iterations 10 --batch_size 30 --inspirations 2 --pw_alpha 3.0
--num_islands 1 --migration_interval 10 --migration_rate 0.1
--sampler_model gemini-2.5-flash [--designer_model <model>] [--hybrid]
```

The designer model defaults to `--sampler_model`; all LLM calls use Gemini (`GEMINI_API_KEY`).
