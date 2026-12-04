from typing import List, Dict

from .design_actions import DESIGN_KEYS
from .prompts.base import RESPONSE_FORMAT, format_response_instructions  # noqa: F401

CONTEXT_FORMAT = """# Supersonic Transport Aircraft Design Context

## Parameter Space
Each aircraft is fuselage + main wing + vertical/horizontal tail + optional canard, defined by
3 discrete booleans and 6 continuous variables:

| Parameter         | Type     | Range      | Description                                                     |
|-------------------|----------|------------|-----------------------------------------------------------------|
| if_cranked        | boolean  | 0/1        | 1 = two-segment cranked wing, 0 = single-sweep wing             |
| if_Ttail          | boolean  | 0/1        | 1 = horizontal tail on top of the fin (T-tail), 0 = on fuselage |
| if_canard         | boolean  | 0/1        | 1 = add a canard surface                                        |
| sweep_in_deg      | float    | 10-50      | Inboard quarter-chord sweep (whole wing if not cranked) [deg]   |
| sweep_out_deg     | float    | 10-70      | Outboard quarter-chord sweep (cranked only) [deg]               |
| canard_x_frac     | float    | 0.1-0.4    | Canard root LE location / fuselage length (canard only)         |
| wing_x_frac       | float    | 0.4-0.7    | Wing root mid-chord location / fuselage length                  |
| break_chord_frac  | float    | 0.1-0.9    | Chord at the crank / root chord (cranked only)                  |
| break_span_frac   | float    | 0.1-0.7    | Crank spanwise location / semi-span (cranked only)              |

## Analysis
SUAVE vortex-lattice method (inviscid): outputs CL, induced drag CDi (includes supersonic
drag due to lift), and L/D = CL/CDi at the reward's Mach number and angle of attack.

## Previous Designs
{design_history}
"""

DESIGN_ENTRY = """Design {idx}:
  - Config: if_cranked={if_cranked}, if_Ttail={if_Ttail}, if_canard={if_canard}
  - Wing: sweep_in_deg={sweep_in_deg}, sweep_out_deg={sweep_out_deg}, wing_x_frac={wing_x_frac}, break_chord_frac={break_chord_frac}, break_span_frac={break_span_frac}
  - Canard: canard_x_frac={canard_x_frac}
  - Metrics: {metrics}
  - Reward: {reward:.4f}
  - Rank: {rank}
"""


def format_context(context: List[Dict]) -> str:
    if not context:
        return CONTEXT_FORMAT.format(design_history="No previous designs available.")
    lines = []
    for i, item in enumerate(context):
        p = item['params']
        metrics = ', '.join(f'{k}={v:.6g}' for k, v in item['metrics'].items()
                            if isinstance(v, (int, float)))
        lines.append(DESIGN_ENTRY.format(
            idx=i + 1, **{k: p[k] for k in DESIGN_KEYS}, metrics=metrics or 'n/a',
            reward=item['reward'], rank=item['ranking']))
    return CONTEXT_FORMAT.format(design_history="\n".join(lines))
