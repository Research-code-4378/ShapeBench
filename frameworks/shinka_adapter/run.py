"""ShinkaEvolve adapter — the LLM evolves a design-sampling program.

The evolved program (initial.py, EVOLVE-BLOCK) returns a batch of designs within
the parameter bounds. evaluate.py runs it once per candidate program, simulates
the batch through ShapeBench and scores the program by the batch-maximum reward;
the batch-best design and its metrics are returned as text feedback. Every
simulated design is logged to results.csv. The run stops once --n_calls
evaluations are spent (the last batch is truncated); num_generations = n_calls
only caps LLM proposals if programs keep failing.

Requires: pip install shinka-evolve, and GEMINI_API_KEY.
"""

import os

from frameworks.core.adapter_utils import EvalLog

HERE = os.path.dirname(os.path.abspath(__file__))

TASK_SYS_MSG = """You are an expert engineering designer and Python programmer.
You are improving a design-sampling function for the ShapeBench environment "{env}".
sample_designs(lower, upper, n, rng) must return an (n, d) numpy array of designs, with
lower <= x <= upper element-wise (values outside are clipped); rng is a numpy Generator.
The parameters, in vector order, and their bounds are:
{bounds}
Each batch is simulated by a ShapeBench surrogate, and the program is scored by the
highest reward in its batch (higher is better). Use the feedback about the best designs
found so far to concentrate samples in promising regions while keeping some exploration."""


def add_args(parser):
    parser.add_argument('--n_calls', type=int, default=500,
                        help='Total evaluations across all generations (default: 500)')
    parser.add_argument('--batch_size', type=int, default=10,
                        help='Designs evaluated per candidate program (default: 10)')
    parser.add_argument('--llm_model', default='gemini-2.5-flash')
    parser.add_argument('--embedding_model', default='gemini-embedding-001')
    parser.add_argument('--num_islands', type=int, default=2)
    parser.add_argument('--max_evaluation_jobs', type=int, default=1)
    parser.add_argument('--max_proposal_jobs', type=int, default=2)
    parser.add_argument('--random_state', type=int, default=0)


def run(environment, args, output_dir):
    from shinka.core import EvolutionConfig, ShinkaEvolveRunner
    from shinka.database import DatabaseConfig
    from shinka.launch import LocalJobConfig

    from frameworks.core.adapter_utils import DesignCodec

    output_dir = os.path.abspath(output_dir)
    codec = DesignCodec(environment)
    log = EvalLog(output_dir, args.n_calls)
    log.reset(environment.get_results_csv_columns())
    env_name = type(environment).__module__.split('.')[1]

    class BudgetedRunner(ShinkaEvolveRunner):
        async def _update_completed_generations(self):
            await super()._update_completed_generations()
            if log.remaining() <= 0 and self.evo_config.num_generations > self.next_generation_to_submit:
                self.evo_config.num_generations = self.next_generation_to_submit

    evo_config = EvolutionConfig(
        task_sys_msg=TASK_SYS_MSG.format(env=env_name, bounds=codec.bounds_table()),
        num_generations=args.n_calls,
        llm_models=[args.llm_model],
        embedding_model=args.embedding_model or None,
        init_program_path=os.path.join(HERE, 'initial.py'),
        results_dir=os.path.join(output_dir, 'shinka'),
        use_text_feedback=True,
        language='python',
    )
    job_config = LocalJobConfig(
        eval_program_path=os.path.join(HERE, 'evaluate.py'),
        extra_cmd_args={'run_config': os.path.join(output_dir, 'run_config.json'),
                        'output_dir': output_dir, 'batch_size': args.batch_size,
                        'seed': args.random_state})
    db_config = DatabaseConfig(db_path=os.path.join(output_dir, 'shinka', 'evolution_db.sqlite'),
                               num_islands=args.num_islands)
    BudgetedRunner(evo_config, job_config, db_config,
                   max_evaluation_jobs=args.max_evaluation_jobs,
                   max_proposal_jobs=args.max_proposal_jobs).run()
    print(f'[ShinkaEvolve] Done. evaluations: {args.n_calls - log.remaining()}')
