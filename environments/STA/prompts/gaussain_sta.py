import random

from .base import format_response_instructions

GENERATE_SYSTEM = """You are an evolutionary optimizer for supersonic transport aircraft configuration design.
Your goal is to generate diverse, novel aircraft configurations by specifying exact parameter VALUES,
including the discrete configuration choices (cranked wing, T-tail, canard).
Improve the reward based on previous results. Explore the design space creatively.
ALL floats MUST have exactly 8 decimal places (e.g., 0.98521047 not 0.9852)."""

GENERATE_STRATEGIES = [
    """**Exploitation Strategy**: Identify the highest-reward designs in the database, study their
    configuration booleans and planform values, and refine what already works.""",

    """**Exploration Strategy**: Identify UNDEREXPLORED regions, in particular configuration
    combinations (if_cranked, if_Ttail, if_canard) that have rarely been tested, and push toward them.""",

    """**Hybrid Strategy**: Pick 2-3 designs with complementary strengths and blend their parameters
    and configuration choices into a novel hybrid.""",

    """**Novel Design Strategy**: Use the database only for general trends and choose a fresh design
    from supersonic aerodynamics first principles (Mach cone, subsonic vs supersonic leading edge,
    lift distribution, interference between lifting surfaces).""",

    "",
]

GENERATE_STRATEGY_NAMES = ["exploit", "diversify", "hybrid", "novel", "no_strategy"]

GENERATE_USER = """{context}

# Task: Generate New Supersonic Transport Design (with Direct Values)

1. **Image Analysis**: If images are provided, they show a top view of the VLM panels coloured by
panel pressure coefficient for representative designs from the population. Use them to learn how
the planform and lifting-surface layout affect the load distribution.

{strategy_block}

2. **Design Reasoning**: Provide 4-6 bullet points that apply the Strategy Focus, draw on database
patterns, and justify the parameters you change.

Design considerations:
- Sweeps are quarter-chord sweeps. The wing is strongly tapered (root chord 33.8 m, tip chord 1.1 m,
  semi-span 12.8 m), so the leading-edge sweep is larger than the quarter-chord sweep.
- Mach cone half-angle is asin(1/M) (41.8 deg at M=1.5); a leading edge swept behind the Mach cone
  (LE sweep > 90 - asin(1/M)) is subsonic and can recover leading-edge suction.
- Non-cranked wings use sweep_in_deg over the whole span; sweep_out_deg, break_chord_frac and
  break_span_frac only act when if_cranked=1. canard_x_frac only acts when if_canard=1.
- The wing root chord, tip chord, semi-span, fuselage and tail sizes are fixed; CL is referenced to
  the main-wing planform area, which changes with the crank geometry.
- Tail and canard positions change interference with the main wing in the VLM.

{response_format}

**Response Format:**

## Analysis
[Assess the representative designs and list 3-4 key changes]

## Reasoning
[4-6 bullet points]

## Design Parameters
[Your JSON with the design parameters as shown in the example above]
"""

GENERATE_FORMAT = """{{
  "if_cranked": <0 or 1>,
  "if_Ttail": <0 or 1>,
  "if_canard": <0 or 1>,
  "sweep_in_deg": <float 10.00000000-50.00000000>,
  "sweep_out_deg": <float 10.00000000-70.00000000>,
  "canard_x_frac": <float 0.10000000-0.40000000>,
  "wing_x_frac": <float 0.40000000-0.70000000>,
  "break_chord_frac": <float 0.10000000-0.90000000>,
  "break_span_frac": <float 0.10000000-0.70000000>,
  "name": "<descriptive_name>"
}}

Replace all <placeholders> with actual values respecting the stated ranges. All nine design
variables are required even when inactive for the chosen configuration."""


def get_generate_prompt(context_str: str, strategy_idx=None) -> str:
    strategy_block = ""
    if strategy_idx is not None:
        strategy_text = GENERATE_STRATEGIES[strategy_idx % len(GENERATE_STRATEGIES)]
        strategy_block = f"\n**Strategy Focus**: {strategy_text}\n" if strategy_text else ""
    return GENERATE_USER.format(
        context=context_str,
        strategy_block=strategy_block,
        response_format=format_response_instructions(GENERATE_FORMAT),
    )


def get_generate_system(strategy_idx=None) -> str:
    return GENERATE_SYSTEM


def sample_strategy():
    idx = random.randint(0, len(GENERATE_STRATEGIES) - 1)
    return idx, GENERATE_STRATEGY_NAMES[idx]
