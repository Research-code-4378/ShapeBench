"""Shared helpers for the flight-point STA rewards (fixed Mach / angle of attack per task)."""

import os

from environments.base_reward import BaseReward

FAIL_REWARD = -5.0


class _NoPromptReward(BaseReward):
    """Flight-point rewards use the environment's default prompt blocks."""

    def get_prompt_blocks(self):
        return None


def run_point(run_sim, design_path, case_dir, aoa, mach):
    """Run the VLM at one flight point in its own sub-directory; return (raw, CL, CDi, L/D)."""
    raw = run_sim(design_path, os.path.join(case_dir, f'aoa{aoa:g}_mach{mach:g}'), aoa=aoa, mach=mach)
    return raw, float(raw['CL']), float(raw['CDi']), float(raw['LtoD'])


def metric_payload(raw, cl, cdi, ld, reward, **extra):
    """Standard (metrics, images, feedback) result dict; `raw` is {} when the simulation failed."""
    feedback = f"L/D={ld:.3f} CL={cl:.4f} CDi={cdi:.6f} reward={reward:.4f} " + \
        ' '.join(f'{k}={v:g}' for k, v in extra.items())
    return {
        'metrics': {'CL': cl, 'CDi': cdi, 'LtoD': ld, 'reward': float(reward), **extra},
        'images': raw.get('images', []),
        'feedback': feedback.strip(),
    }
