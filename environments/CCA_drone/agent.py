"""
LLM agent for CCA Drone design optimization.
"""
import json
import os
import re
from typing import List, Dict, Any, Optional, Tuple

from dotenv import load_dotenv

from .design_actions import run_action_cca, gaussian_cca

genai = None


def _init_genai():
    global genai
    if genai is not None:
        return
    import google.generativeai as _genai
    genai = _genai
    _env_dir = os.path.dirname(__file__)
    for _dotenv_path in [
        os.path.join(_env_dir, ".env"),
        os.path.join(os.path.dirname(os.path.dirname(_env_dir)), "frameworks", ".env"),
        os.path.expanduser("~/.env"),
    ]:
        if os.path.exists(_dotenv_path):
            load_dotenv(_dotenv_path)
            break
    api_key = (os.getenv("GOOGLE_API_KEY")
               or os.getenv("GEMINI_API_KEY")
               or os.getenv("GEMINI_KEY"))
    if api_key:
        genai.configure(api_key=api_key)
    else:
        print("[CCA agent] Warning: Google API Key not found.")


_env_format_context = None
_llm_backend = None
_image_analyzer = None


def set_env_format_context(fn):
    global _env_format_context
    _env_format_context = fn


def set_llm_backend(backend, image_analyzer=None):
    global _llm_backend, _image_analyzer
    _llm_backend = backend
    _image_analyzer = image_analyzer


def set_designer_model(name: str):
    """Select LLM model by name (passed through to genai if using direct Gemini)."""
    pass  # model selection is done at call time via _llm_backend


def extract_structured_response(text: str) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    analysis = rationale = json_str = None

    m = re.search(r'<ANALYSIS>(.*?)</ANALYSIS>', text, re.DOTALL)
    if m:
        analysis = m.group(1).strip()
    m = re.search(r'<DESIGN_RATIONALE>(.*?)</DESIGN_RATIONALE>', text, re.DOTALL)
    if m:
        rationale = m.group(1).strip()
    m = re.search(r'<DESIGN>(.*?)</DESIGN>', text, re.DOTALL)
    if m:
        inner = m.group(1).strip()
        s, e = inner.find('{'), inner.rfind('}') + 1
        if s != -1 and e > s:
            json_str = inner[s:e]

    if not analysis:
        m = re.search(r'##\s*Analysis\s*\n(.*?)(?=##|\{|$)', text, re.DOTALL | re.IGNORECASE)
        if m:
            analysis = m.group(1).strip()
    if not rationale:
        m = re.search(r'##\s*(?:Design\s+)?Reasoning\s*\n(.*?)(?=##|\{|$)', text, re.DOTALL | re.IGNORECASE)
        if m:
            rationale = m.group(1).strip()
    if json_str is None:
        m = re.search(r'##\s*Design\s+Parameters\s*\n.*?(\{.*?\})', text, re.DOTALL | re.IGNORECASE)
        if m:
            json_str = m.group(1).strip()
        else:
            s, e = text.find('{'), text.rfind('}') + 1
            if s != -1 and e > s:
                json_str = text[s:e]

    return analysis, rationale, json_str


def get_gemini_response(
    system_prompt: str,
    user_prompt: str,
    images: List[Any] = None,
    temperature: float = 1.0,
    return_full: bool = False,
):
    _init_genai()
    try:
        model = genai.GenerativeModel(
            'gemini-2.0-flash',
            system_instruction=system_prompt,
        )
        content = [user_prompt] + (list(images) if images else [])
        generation_config = genai.types.GenerationConfig(temperature=temperature)
        response = model.generate_content(content, generation_config=generation_config)
        text = response.text

        analysis, rationale, json_str = extract_structured_response(text)

        if json_str is None:
            print(f"[CCA agent] No JSON found in response: {text[:300]}")
            return ({}, analysis, rationale) if return_full else {}

        params = json.loads(json_str)
        return (params, analysis, rationale) if return_full else params

    except json.JSONDecodeError as e:
        print(f"[CCA agent] JSON Parse Error: {e}")
        return ({}, None, None) if return_full else {}
    except Exception as e:
        print(f"[CCA agent] Gemini Error: {e}")
        return ({}, None, None) if return_full else {}


REQUIRED_KEYS = [
    "dihedral_angle", "max_wing_blend", "inlet_angle_1", "inlet_angle_2",
    "wing_position", "rear_point_x", "inlet_location", "naca_code",
    "fore_top_angle", "aft_top_angle", "top_height_aft", "bottom_height_aft",
    "wing_span", "rear_tail_offset", "root_chord", "tail_root_chord",
]


def _build_system_prompt() -> str:
    return (
        "You are an expert aerodynamicist optimizing a CCA drone design using a Transolver "
        "surrogate model. Propose new geometric parameter values to improve the objective. "
        "Respond with a valid JSON object containing only the 16 geometry parameters. "
        "Use floating point values within the stated bounds."
    )


def _build_user_prompt(ctx_text: str) -> str:
    from .design_actions import PARAM_BOUNDS, DEFAULT_FLIGHT
    example = {k: round((PARAM_BOUNDS[k][0] + PARAM_BOUNDS[k][1]) / 2, 4) for k in REQUIRED_KEYS}
    return (
        f"{ctx_text}\n\n"
        "Based on the design history above, propose new geometry parameters to improve the objective.\n"
        "Respond with ONLY a JSON object with these 16 keys:\n"
        f"{json.dumps(list(REQUIRED_KEYS), indent=2)}\n\n"
        f"Example (midpoint values):\n{json.dumps(example, indent=2)}"
    )


def run_llm_action_cca(
    action: str,
    context: List[Dict],
    output_dir: str,
    name: str = "design",
    temperature: float = 1.0,
    debug_dir: str = None,
    strategy_idx: int = None,
    random_strategy: bool = True,
) -> Optional[str]:
    os.makedirs(output_dir, exist_ok=True)
    ctx_fn = _env_format_context if _env_format_context is not None else (
        lambda c: str(c))
    ctx_text = ctx_fn(context)
    images = [img for item in context for img in item.get("images", [])]

    system_prompt = _build_system_prompt()
    user_prompt = _build_user_prompt(ctx_text)

    params = {}
    analysis = rationale = text = None

    if _llm_backend is not None:
        augmented = user_prompt
        if images and _image_analyzer is not None:
            try:
                img_analysis = _image_analyzer(images)
                augmented = f"[Image Analysis]\n{img_analysis}\n\n{user_prompt}"
            except Exception as e:
                print(f"[CCA agent] Image analysis error: {e}")
        try:
            text, _tokens, _logprobs = _llm_backend(system_prompt, augmented, temperature)
            analysis, rationale, json_str = extract_structured_response(text)
            params = json.loads(json_str) if json_str else {}
        except Exception as e:
            print(f"[CCA agent] LLM backend error: {e}")
            params = {}
    else:
        params, analysis, rationale = get_gemini_response(
            system_prompt, user_prompt, images,
            temperature=temperature, return_full=True,
        )

    if debug_dir:
        os.makedirs(debug_dir, exist_ok=True)
        with open(os.path.join(debug_dir, "context.txt"), "w") as f:
            f.write(ctx_text)
        if text:
            with open(os.path.join(debug_dir, "llm_response.txt"), "w") as f:
                f.write(text)
        if params:
            with open(os.path.join(debug_dir, "llm_params.json"), "w") as f:
                json.dump(params, f, indent=2)

    if not params or not all(k in params for k in REQUIRED_KEYS):
        print(f"[CCA agent] LLM did not return valid params, falling back to Gaussian.")
        from .design_actions import PARAM_BOUNDS
        params = {k: float((PARAM_BOUNDS[k][0] + PARAM_BOUNDS[k][1]) / 2) for k in REQUIRED_KEYS}

    if action in ("gaussian", "gaussain"):
        return gaussian_cca(params=params, out_dir=output_dir, name=name)

    print(f"[CCA agent] Unknown action: {action}")
    return None
