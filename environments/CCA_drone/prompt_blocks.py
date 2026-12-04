"""
LLM prompt templates for CCA Drone design optimization.
"""
from typing import List, Dict

CONTEXT_FORMAT = """# CCA Drone Design Context

## Parameter Space
Each CCA drone design is defined by 16 geometry parameters and 3 flight conditions:

| Parameter         | Type       | Bounds                | Description                          |
|-------------------|------------|-----------------------|--------------------------------------|
| dihedral_angle    | continuous | [0.25, 15.0] deg      | Wing dihedral angle                  |
| max_wing_blend    | continuous | [25.0, 1000.0] mm     | Max wing blend radius                |
| inlet_angle_1     | continuous | [0.0, 45.0] deg       | Inlet angle 1                        |
| inlet_angle_2     | continuous | [0.0, 10.0] deg       | Inlet angle 2                        |
| wing_position     | continuous | [0.22, 0.51]          | Wing position (chord fraction)       |
| rear_point_x      | continuous | [4500, 7500] mm       | Rear fuselage x-position             |
| inlet_location    | continuous | [0.2, 0.6]            | Inlet location (chord fraction)      |
| naca_code         | discrete   | {0,1,2,3}             | NACA profile index (0→1412, 1→0012, 2→2408, 3→4412) |
| fore_top_angle    | continuous | [0.0, 10.0] deg       | Fore top angle                       |
| aft_top_angle     | continuous | [12.0, 32.5] deg      | Aft top angle                        |
| top_height_aft    | continuous | [36.0, 220.0] mm      | Top height at aft section            |
| bottom_height_aft | continuous | [38.0, 208.0] mm      | Bottom height at aft section         |
| wing_span         | continuous | [6500, 20000] mm      | Total wing span                      |
| rear_tail_offset  | continuous | [992.0, 1770.0] mm    | Rear tail offset                     |
| root_chord        | continuous | [1431.0, 2700.0] mm   | Wing root chord length               |
| tail_root_chord   | continuous | [800.0, 1200.0] mm    | Tail root chord length               |
| velocity_magnitude| continuous | [17.15, 171.5] m/s    | Freestream velocity                  |
| alpha             | continuous | [-8.0, 10.0] deg      | Angle of attack                      |
| altitude_m        | continuous | [0.0, 10000.0] m      | Flight altitude                      |

## Objective
{objective}

## Previous Designs
{design_history}
"""

DESIGN_ENTRY = """Design {idx}:
  Geometry: dihedral={dihedral_angle:.2f}, blend={max_wing_blend:.1f}, \
inlet1={inlet_angle_1:.2f}, inlet2={inlet_angle_2:.2f}, \
wing_pos={wing_position:.3f}, rear_x={rear_point_x:.1f}, \
inlet_loc={inlet_location:.3f}, naca={naca_code:.0f}, \
fore={fore_top_angle:.2f}, aft={aft_top_angle:.2f}, \
top_h={top_height_aft:.1f}, bot_h={bottom_height_aft:.1f}, \
span={wing_span:.1f}, tail_off={rear_tail_offset:.1f}, \
root_c={root_chord:.1f}, tail_c={tail_root_chord:.1f}
  Flight: V={velocity_magnitude:.1f} m/s, alpha={alpha:.2f} deg, alt={altitude_m:.1f} m
  Reward: {reward:.4f}  Rank: {rank}
"""

RESPONSE_FORMAT = """
Respond ONLY with a valid JSON object (no markdown, no schema definitions).
ALL floats MUST have at least 4 decimal places.

Example response format:
{example_json}
"""


def format_context(context: List[Dict], objective: str = "Maximize L/D ratio") -> str:
    if not context:
        return CONTEXT_FORMAT.format(
            objective=objective,
            design_history="No previous designs available.",
        )

    history_lines = []
    from .design_actions import GEO_KEYS, FLIGHT_KEYS, DEFAULT_FLIGHT
    for i, item in enumerate(context):
        p = item.get("params", {})
        entry = DESIGN_ENTRY.format(
            idx=i + 1,
            dihedral_angle=p.get("dihedral_angle", 7.0),
            max_wing_blend=p.get("max_wing_blend", 500.0),
            inlet_angle_1=p.get("inlet_angle_1", 22.5),
            inlet_angle_2=p.get("inlet_angle_2", 5.0),
            wing_position=p.get("wing_position", 0.36),
            rear_point_x=p.get("rear_point_x", 6000.0),
            inlet_location=p.get("inlet_location", 0.4),
            naca_code=p.get("naca_code", 1.0),
            fore_top_angle=p.get("fore_top_angle", 5.0),
            aft_top_angle=p.get("aft_top_angle", 22.0),
            top_height_aft=p.get("top_height_aft", 128.0),
            bottom_height_aft=p.get("bottom_height_aft", 123.0),
            wing_span=p.get("wing_span", 13250.0),
            rear_tail_offset=p.get("rear_tail_offset", 1381.0),
            root_chord=p.get("root_chord", 2065.5),
            tail_root_chord=p.get("tail_root_chord", 1000.0),
            velocity_magnitude=p.get("velocity_magnitude", DEFAULT_FLIGHT["velocity_magnitude"]),
            alpha=p.get("alpha", DEFAULT_FLIGHT["alpha"]),
            altitude_m=p.get("altitude_m", DEFAULT_FLIGHT["altitude_m"]),
            reward=item.get("reward", 0.0),
            rank=item.get("ranking", "N/A"),
        )
        history_lines.append(entry)

    return CONTEXT_FORMAT.format(
        objective=objective,
        design_history="\n".join(history_lines),
    )


def format_response_instructions(example_json: str) -> str:
    return RESPONSE_FORMAT.format(example_json=example_json)
