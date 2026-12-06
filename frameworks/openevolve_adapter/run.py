"""OpenEvolve adapter — the LLM evolves design JSON files directly.

Each OpenEvolve "program" is an environment design JSON. The LLM proposes full
rewrites (diff_based_evolution off), OpenEvolve's MAP-Elites database keeps the
population, and evaluator.py clips every proposal to the parameter bounds before
simulating it through ShapeBench. One OpenEvolve iteration = one evaluation, so
--n_calls bounds the total evaluations (initial design included).

Requires: pip install openevolve, and GEMINI_API_KEY (OpenAI-compatible Gemini endpoint).
"""

import json
import os

import yaml

from frameworks.core.adapter_utils import DesignCodec, EvalLog

HERE = os.path.dirname(os.path.abspath(__file__))
GEMINI_OPENAI_BASE = 'https://generativelanguage.googleapis.com/v1beta/openai/'


def add_args(parser):
    parser.add_argument('--n_calls', type=int, default=500,
                        help='Total evaluations including the initial design (default: 500)')
    parser.add_argument('--llm_model', default='gemini-2.5-flash')
    parser.add_argument('--api_base', default=GEMINI_OPENAI_BASE,
                        help='OpenAI-compatible endpoint for --llm_model')
    parser.add_argument('--population_size', type=int, default=50)
    parser.add_argument('--num_islands', type=int, default=3)
    parser.add_argument('--parallel_evaluations', type=int, default=2)
    parser.add_argument('--feature_dimensions', nargs='+', default=None,
                        help='MAP-Elites axes; evaluator metric names (default: OpenEvolve default)')
    parser.add_argument('--checkpoint_interval', type=int, default=10)
    parser.add_argument('--random_state', type=int, default=42)


def _write_templates(environment, codec, template_dir):
    os.makedirs(template_dir, exist_ok=True)
    env_name = type(environment).__module__.split('.')[1]
    with open(os.path.join(HERE, 'templates', 'system_message.txt')) as f:
        system = f.read().replace('<ENV>', env_name).replace('<BOUNDS>', codec.bounds_table())
    with open(os.path.join(template_dir, 'system_message.txt'), 'w') as f:
        f.write(system)
    with open(os.path.join(HERE, 'templates', 'full_rewrite_user.txt')) as f, \
            open(os.path.join(template_dir, 'full_rewrite_user.txt'), 'w') as g:
        g.write(f.read())


def run(environment, args, output_dir):
    from openevolve import run_evolution

    if not os.getenv('GEMINI_API_KEY'):
        raise RuntimeError('GEMINI_API_KEY is not set')
    output_dir = os.path.abspath(output_dir)
    codec = DesignCodec(environment)
    log = EvalLog(output_dir, args.n_calls)
    log.reset(environment.get_results_csv_columns())

    initial = environment.write_design(0.5 * (codec.lb + codec.ub),
                                       os.path.join(output_dir, 'initial'), 'initial')
    template_dir = os.path.join(output_dir, 'templates')
    _write_templates(environment, codec, template_dir)

    database = {'population_size': args.population_size, 'num_islands': args.num_islands,
                'random_seed': args.random_state}
    if args.feature_dimensions:
        database['feature_dimensions'] = args.feature_dimensions
    config = {
        'max_iterations': args.n_calls - 1,
        'checkpoint_interval': args.checkpoint_interval,
        'random_seed': args.random_state,
        'language': 'json',
        'file_suffix': '.json',
        'diff_based_evolution': False,
        'llm': {'api_base': args.api_base, 'api_key': '${GEMINI_API_KEY}',
                'models': [{'name': args.llm_model, 'weight': 1.0}]},
        'prompt': {'template_dir': template_dir},
        'database': database,
        'evaluator': {'parallel_evaluations': args.parallel_evaluations},
    }
    config_path = os.path.join(output_dir, 'openevolve_config.yaml')
    with open(config_path, 'w') as f:
        yaml.safe_dump(config, f, sort_keys=False)

    os.environ['OE_RUN_CONFIG'] = os.path.join(output_dir, 'run_config.json')
    os.environ['OE_OUTPUT_DIR'] = output_dir
    result = run_evolution(initial_program=initial,
                           evaluator=os.path.join(HERE, 'evaluator.py'),
                           config=config_path, iterations=args.n_calls - 1,
                           output_dir=os.path.join(output_dir, 'openevolve'), cleanup=False)

    with open(os.path.join(output_dir, 'results.json'), 'w') as f:
        json.dump({'best_score': result.best_score, 'best_metrics': result.metrics,
                   'best_design': json.loads(result.best_code) if result.best_code else None},
                  f, indent=2)
    print(f'[OpenEvolve] Done. Best reward: {result.best_score:.6f}  '
          f'evaluations: {args.n_calls - log.remaining()}')
