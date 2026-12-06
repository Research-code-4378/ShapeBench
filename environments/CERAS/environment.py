import os
import numpy as np

from environments.base import BaseEnvironment
from environments.base_reward import BaseReward
from . import prompt_blocks
from .design_actions import KEYS, BOUNDS, read_design_json, save_design_json, gaussain_ceras
from .mda import run_mda


class CERASEnvironment(BaseEnvironment):
    """FAST-OAD MDA of the CeRAS (A320-like) aircraft with mixed design variables."""

    def __init__(self, reward: BaseReward, **kwargs):
        self.reward = reward

    def _run_sim(self, design_path: str, case_dir: str) -> dict:
        """Run one FAST-OAD MDA; return raw outputs (see mda.run_mda)."""
        return run_mda(read_design_json(design_path), case_dir)

    def simulate(self, design_path: str, case_dir: str, **kwargs) -> tuple:
        os.makedirs(case_dir, exist_ok=True)
        return self.reward.evaluate(self._run_sim, design_path, case_dir)

    def build_context_entry(self, db_entry) -> dict:
        results = db_entry[3] if len(db_entry) > 3 else {}
        results = results if isinstance(results, dict) else {}
        images = [p for p in results.get('images', []) if isinstance(p, str) and os.path.exists(p)]
        return {
            'params': read_design_json(db_entry[0]),
            'reward': db_entry[2],
            'ranking': db_entry[1],
            'metrics': results.get('metrics', {}),
            'feedback': results.get('feedback', ''),
            'images': images,
        }

    def get_prompt_blocks(self) -> dict:
        reward_pb = self.reward.get_prompt_blocks()
        if reward_pb is not None:
            return reward_pb
        return {
            'format_context': prompt_blocks.format_context,
            'format_response_instructions': prompt_blocks.format_response_instructions,
            'CONTEXT_FORMAT': prompt_blocks.CONTEXT_FORMAT,
            'DESIGN_ENTRY': prompt_blocks.DESIGN_ENTRY,
            'RESPONSE_FORMAT': prompt_blocks.RESPONSE_FORMAT,
        }

    def run_llm_action(self, action, context_entries, output_dir, name,
                       debug_dir=None, parent_path=None, scratchpad=""):
        from . import agent
        agent.set_env_format_context(self.get_prompt_blocks()['format_context'])
        return agent.run_llm_action_ceras(
            action, context_entries, output_dir, name=name, debug_dir=debug_dir)

    def set_designer_model(self, name: str):
        from . import agent
        agent.set_designer_model(name)

    def set_llm_backend(self, backend, image_analyzer=None):
        from . import agent
        agent.set_llm_backend(backend, image_analyzer)

    def sample_gaussian(self, mean_params: dict, output_dir: str, name: str,
                        std_scale: float = 1.0) -> str:
        return gaussain_ceras(mean_params, output_dir, name, std_scale=std_scale)

    def get_param_bounds(self):
        lb = np.array([BOUNDS[k][0] for k in KEYS], dtype=float)
        ub = np.array([BOUNDS[k][1] for k in KEYS], dtype=float)
        return lb, ub

    def get_named_param_bounds(self):
        return dict(BOUNDS)

    def write_design(self, x, output_dir: str, name: str) -> str:
        """Continuous entries are clipped; discrete/categorical entries snap to the nearest level."""
        os.makedirs(output_dir, exist_ok=True)
        return save_design_json(os.path.join(output_dir, f'{name}.json'),
                                {k: x[i] for i, k in enumerate(KEYS)}, name)

    def read_design(self, design_path: str):
        d = read_design_json(design_path)
        return np.array([float(d[k]) for k in KEYS])

    def get_results_csv_columns(self):
        return ['fuel_mass_kg', 'static_margin']

    def get_results_csv_row(self, metrics):
        fuel, sm = metrics.get('fuel_mass'), metrics.get('static_margin')
        return [f'{fuel:.2f}' if fuel is not None else 'nan',
                f'{sm:.5f}' if sm is not None else 'nan']
