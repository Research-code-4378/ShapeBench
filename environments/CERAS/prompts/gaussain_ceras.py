import random

from .base import format_response_instructions

GENERATE_SYSTEM = """You are an evolutionary optimizer for conceptual aircraft design (CeRAS A320-like airliner, FAST-OAD MDA).
Your goal is to generate diverse, novel aircraft configurations by specifying exact parameter VALUES.
Improve the reward (lower mission fuel mass with a static margin between 0.05 and 0.10) based on previous results.
ALL floats MUST have exactly 8 decimal places (e.g., 0.98521047 not 0.9852)."""

GENERATE_STRATEGIES = [
    """**Exploitation Strategy**: Identify the highest-reward designs in the database, study their parameter
    patterns, and propose values that refine what already works to further reduce fuel mass while keeping
    the static margin feasible.""",

    """**Exploration Strategy**: Identify UNDEREXPLORED regions of the parameter space (rarely tested
    discrete/categorical combinations, boundary values) and propose a design distinct from the population.""",

    """**Hybrid Strategy**: Pick 2-3 designs with complementary strengths (e.g., one with low fuel, another
    with a well-placed static margin) and blend their parameters into a novel hybrid configuration.""",

    """**Novel Design Strategy**: Use the database only for general trends, then choose a fresh configuration
    from aircraft-design first principles rather than mimicking existing designs.""",

    "",
]

GENERATE_STRATEGY_NAMES = ["exploit", "diversify", "hybrid", "novel", "no_strategy"]

GENERATE_USER = """{context}

# Task: Generate New CeRAS Aircraft Design (with Direct Values)

1. **Image Analysis**: If images are provided, they show the top-view geometry (wing, fuselage, tails) of a
representative design from the population (Design 1 above). Use it to learn parameter-geometry mappings,
NOT to modify this specific design.

{strategy_block}

2. **Design Reasoning**: Think step-by-step about what NEW design should be explored. In 4-6 bullet points:
- Apply the Strategy Focus above
- Draw insights from the database (which parameters correlate with low fuel / feasible static margin?)
- Identify specific parameters to change and WHY

Design considerations:
- Higher wing aspect ratio reduces induced drag but increases wing mass
- Wing sweep and taper change wave drag, wing mass, and the aerodynamic centre location
- The static margin depends on the wing position (wing_mac_x) relative to the CG, and on the tail sizes/types
- Tail aspect ratios and tail type change tail efficiency, tail area, and empennage mass
- Engine count/position change engine mass, wing bending relief, CG location, and nacelle drag
- Cruise altitude changes flight Reynolds number and engine operating conditions

{response_format}

**Response Format:**

## Analysis
[Assess the population and the representative design; list 3-4 key changes]

## Reasoning
[4-6 bullet points]

## Design Parameters
[Your JSON with the design parameters as shown in the example above]
"""

GENERATE_FORMAT = """{
  "wing_mac_x": <float 16.00000000-18.00000000>,
  "wing_ar": <float 5.00000000-11.00000000>,
  "vt_ar": <float 1.50000000-6.00000000>,
  "ht_ar": <float 1.50000000-6.00000000>,
  "wing_taper": <float 0.00000000-1.00000000>,
  "wing_sweep": <float 20.00000000-30.00000000>,
  "cruise_altitude_ft": <int: 30000, 32000, 34000, or 36000>,
  "engine_count": <int: 2, 3, or 4>,
  "tail_type": <int: 0 (conventional tail) or 1 (T-tail)>,
  "engine_position": <int: 0 (rear fuselage) or 1 (front/under wing)>,
  "name": "<descriptive_name>"
}

Replace all <placeholders> with actual values respecting the stated ranges."""


def get_generate_prompt(context_str: str, strategy_idx=None) -> str:
    strategy_block = ""
    if strategy_idx is not None:
        text = GENERATE_STRATEGIES[strategy_idx % len(GENERATE_STRATEGIES)]
        strategy_block = f"\n**Strategy Focus**: {text}\n" if text else ""
    return GENERATE_USER.format(context=context_str, strategy_block=strategy_block,
                                response_format=format_response_instructions(GENERATE_FORMAT))


def get_generate_system(strategy_idx=None) -> str:
    return GENERATE_SYSTEM


def sample_strategy():
    idx = random.randint(0, len(GENERATE_STRATEGIES) - 1)
    return idx, GENERATE_STRATEGY_NAMES[idx]
