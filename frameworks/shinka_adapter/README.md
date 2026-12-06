# ShinkaEvolve adapter

[ShinkaEvolve](https://github.com/SakanaAI/ShinkaEvolve) evolves a **design-sampling
program**. `initial.py` contains `sample_designs(lower, upper, n, rng)` inside an
EVOLVE-BLOCK (initially uniform random sampling); Shinka's LLM edits it via
diff / full / crossover patches.

- `evaluate.py` is Shinka's evaluation script. It runs the candidate once, clips the
  batch of `--batch_size` designs to the bounds, simulates each through ShapeBench
  and scores the program by the **batch-maximum reward** (`combined_score`). The
  batch-best design and its metrics are returned as text feedback to the LLM.
- Every simulated design is logged to `results.csv` (`particle` = Shinka generation).
  The run stops once `--n_calls` evaluations are spent; the last batch is truncated.
  Programs that crash or return a wrongly shaped batch are marked incorrect and use no evaluations.

```bash
pip install shinka-evolve
export GEMINI_API_KEY=...
python run_benchmark.py --framework shinka_adapter --environment STA --reward <reward> \
    --n_calls 500 --batch_size 10
```

Other options: `--llm_model` (default `gemini-2.5-flash`), `--embedding_model`
(default `gemini-embedding-001`), `--num_islands`, `--max_evaluation_jobs` (default 1),
`--max_proposal_jobs` (default 2), `--random_state`. All other settings, including LLM
temperatures, are ShinkaEvolve defaults.
