import os
import json
import numpy as np

from environments.base import BaseEnvironment
from environments.base_reward import BaseReward
from . import prompt_blocks
from .design_actions import BOUNDS, DESIGN_KEYS, from_vector, load_design_json, save_design_json
from .sta_vlm import run_vlm, plot_planform

DEFAULT_AOA_DEG = 2.5
DEFAULT_MACH = 1.5


def run_sim(design_path: str, case_dir: str, aoa=DEFAULT_AOA_DEG, mach=DEFAULT_MACH) -> dict:
    """Run one SUAVE VLM analysis; return CL, CDi, LtoD, a planform PNG and the flight condition."""
    os.makedirs(case_dir, exist_ok=True)
    design = load_design_json(design_path)
    cl, cdi, vehicle, res = run_vlm(design, aoa, mach)
    ld = cl / cdi
    png = os.path.join(case_dir, 'planform.png')
    plot_planform(res, design, f'M={mach:g}  alpha={aoa:g} deg  CL={cl:.4f}  CDi={cdi:.5f}  L/D={ld:.2f}', png)
    out = {'CL': cl, 'CDi': cdi, 'LtoD': ld, 'aoa': float(aoa), 'mach': float(mach),
           'S_ref': float(vehicle.reference_area)}
    with open(os.path.join(case_dir, 'vlm_results.json'), 'w') as f:
        json.dump({**out, 'design': design}, f, indent=2)
    return {**out, 'images': [png]}


class STAEnvironment(BaseEnvironment):
    """Supersonic transport aircraft (mixed-integer configuration) evaluated with SUAVE VLM."""

    def __init__(self, reward: BaseReward, **kwargs):
        self.reward = reward

    def simulate(self, design_path: str, case_dir: str, **kwargs) -> tuple:
        os.makedirs(case_dir, exist_ok=True)
        return self.reward.evaluate(run_sim, design_path, case_dir)

    def build_context_entry(self, db_entry) -> dict:
        params = load_design_json(db_entry[0])
        results = db_entry[3] if len(db_entry) > 3 else {}
        return {
            'params': params,
            'reward': db_entry[2],
            'ranking': db_entry[1],
            'metrics': results.get('metrics', {}),
            'feedback': results.get('feedback', ''),
            'images': [p for p in results.get('images', []) if os.path.exists(p)],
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
        return agent.run_llm_action_sta(action, context_entries, output_dir, name=name, debug_dir=debug_dir)

    def set_designer_model(self, name: str):
        from . import agent
        agent.set_designer_model(name)

    def set_llm_backend(self, backend, image_analyzer=None):
        from . import agent
        agent.set_llm_backend(backend, image_analyzer)

    def sample_gaussian(self, mean_params: dict, output_dir: str, name: str, std_scale: float = 1.0) -> str:
        from .design_actions import gaussain_sta
        return gaussain_sta(params=mean_params, out_dir=output_dir, name=name, std_scale=std_scale)

    def get_param_bounds(self):
        lb = np.array([BOUNDS[k][0] for k in DESIGN_KEYS])
        ub = np.array([BOUNDS[k][1] for k in DESIGN_KEYS])
        return lb, ub

    def get_named_param_bounds(self):
        return dict(BOUNDS)

    def write_design(self, x, output_dir: str, name: str) -> str:
        os.makedirs(output_dir, exist_ok=True)
        return save_design_json(os.path.join(output_dir, f'{name}.json'), from_vector(x), name)

    def read_design(self, design_path: str):
        design = load_design_json(design_path)
        return np.array([float(design[k]) for k in DESIGN_KEYS])

    def get_results_csv_columns(self):
        return ['CL', 'CDi', 'LtoD']

    def get_results_csv_row(self, metrics):
        return [f"{metrics[k]:.6f}" if k in metrics else '' for k in self.get_results_csv_columns()]
