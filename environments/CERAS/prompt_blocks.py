from typing import List, Dict

from .prompts.base import RESPONSE_FORMAT, format_response_instructions  # noqa: F401

CONTEXT_FORMAT = """# CeRAS Aircraft Design Context (FAST-OAD MDA)

## Parameter Space
Each design is a variant of the CeRAS A320-like reference aircraft (150 pax, Mach 0.78),
sized by a FAST-OAD multidisciplinary analysis (geometry, weights, aerodynamics, mission)
on the CeRAS MTOW mission (2500 NM main route with 17 t payload, diversion, holding, reserve).

| Parameter          | Type        | Range / Levels                         | Description                                  |
|--------------------|-------------|----------------------------------------|----------------------------------------------|
| wing_mac_x         | continuous  | 16.0 - 18.0 m                          | x position of wing MAC quarter-chord         |
| wing_ar            | continuous  | 5.0 - 11.0                             | Wing aspect ratio                            |
| vt_ar              | continuous  | 1.5 - 6.0                              | Vertical tail aspect ratio                   |
| ht_ar              | continuous  | 1.5 - 6.0                              | Horizontal tail aspect ratio                 |
| wing_taper         | continuous  | 0.0 - 1.0                              | Wing taper ratio                             |
| wing_sweep         | continuous  | 20.0 - 30.0 deg                        | Wing quarter-chord sweep                     |
| cruise_altitude_ft | discrete    | 30000, 32000, 34000, 36000             | Cruise altitude (ft)                         |
| engine_count       | discrete    | 2, 3, 4                                | Number of engines                            |
| tail_type          | categorical | 0 = conventional tail, 1 = T-tail      | Tail geometry                                |
| engine_position    | categorical | 0 = rear fuselage, 1 = front/under wing | Engine position                             |

## Objective
Minimize mission block fuel mass (kg) subject to 0.05 < static margin < 0.10.
Reward = -fuel_mass - 5000 * (static-margin violation); failed MDAs get -100000.

## Previous Designs
{design_history}
"""

DESIGN_ENTRY = """Design {idx}:
  - Wing: mac_x={wing_mac_x}, AR={wing_ar}, taper={wing_taper}, sweep={wing_sweep}
  - Tails: vt_ar={vt_ar}, ht_ar={ht_ar}, tail_type={tail_type}
  - Propulsion/mission: engine_count={engine_count}, engine_position={engine_position}, cruise_altitude_ft={cruise_altitude_ft}
  - Result: {feedback}
  - Reward: {reward:.4f}
  - Rank: {rank}
"""


def format_context(context: List[Dict]) -> str:
    if not context:
        return CONTEXT_FORMAT.format(design_history="No previous designs available.")
    history = [
        DESIGN_ENTRY.format(idx=i + 1, **item['params'], feedback=item.get('feedback', ''),
                            reward=item.get('reward', 0.0), rank=item.get('ranking', 'N/A'))
        for i, item in enumerate(context)
    ]
    return CONTEXT_FORMAT.format(design_history='\n'.join(history))
