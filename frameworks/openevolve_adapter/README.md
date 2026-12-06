# OpenEvolve adapter

[OpenEvolve](https://github.com/codelion/openevolve) evolves the **design JSON itself**:
each "program" is an environment design file, which the LLM rewrites in full
(`diff_based_evolution: false`) given its fitness, metrics and MAP-Elites feature
coordinates. No ShapeEvolve prompt stack (`agent.py`, prompt blocks, reflection) is used.

- `run.py` writes the midpoint design via `env.write_design`, generates
  `openevolve_config.yaml` and `templates/` (system prompt with the parameter
  bounds; `full_rewrite_user.txt` is OpenEvolve's default with "program" → "design"),
  then calls `openevolve.run_evolution`.
- `evaluator.py` runs in OpenEvolve's worker processes: it rebuilds the environment
  from `run_config.json` (`OE_RUN_CONFIG`), parses the proposal, **clips it to the
  parameter bounds**, writes it with `env.write_design` and simulates it. Malformed
  proposals raise an error and are not simulated.
- One iteration = one evaluation; `--n_calls` caps the total (initial design included).
  All evaluations are logged to `results.csv`; the best design is in `results.json`.

```bash
pip install openevolve pyyaml
export GEMINI_API_KEY=...
python run_benchmark.py --framework openevolve_adapter --environment STA --reward <reward> \
    --n_calls 500 --population_size 50 --num_islands 3 --parallel_evaluations 2
```

Other options: `--llm_model` (default `gemini-2.5-flash`), `--api_base`
(OpenAI-compatible endpoint, default Gemini's), `--feature_dimensions` (evaluator metric
names; default OpenEvolve's), `--checkpoint_interval`, `--random_state`. All other
settings, including LLM temperature, are OpenEvolve defaults.
