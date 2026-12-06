import os
import re
import json
from typing import List, Dict, Any, Optional, Tuple

from dotenv import load_dotenv

from .design_actions import DESIGN_KEYS, run_action_sta, validate_design
from .prompts import gaussain_sta as gaussain_prompts

genai = None
_env_format_context = None
_llm_backend = None
_image_analyzer = None

_designer_model = 'gemini-2.5-flash'


def set_designer_model(name: str):
    global _designer_model
    _designer_model = name


def _init_genai():
    global genai
    if genai is not None:
        return
    import google.generativeai as _genai
    genai = _genai
    env_dir = os.path.dirname(__file__)
    for dotenv_path in [os.path.join(env_dir, '.env'),
                        os.path.join(os.path.dirname(os.path.dirname(env_dir)), 'frameworks', '.env')]:
        if os.path.exists(dotenv_path):
            load_dotenv(dotenv_path)
            break
    api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY") or os.getenv("GEMINI_KEY")
    if not api_key:
        raise RuntimeError("Google API key not found (GOOGLE_API_KEY / GEMINI_API_KEY / GEMINI_KEY).")
    genai.configure(api_key=api_key)


def set_env_format_context(fn):
    global _env_format_context
    _env_format_context = fn


def set_llm_backend(backend, image_analyzer=None):
    global _llm_backend, _image_analyzer
    _llm_backend = backend
    _image_analyzer = image_analyzer


def extract_structured_response(text: str) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    def section(pattern):
        m = re.search(pattern, text, re.DOTALL | re.IGNORECASE)
        return m.group(1).strip() if m else None

    analysis = section(r'<ANALYSIS>(.*?)</ANALYSIS>') or section(r'##\s*Analysis\s*\n(.*?)(?=##|\{|$)')
    rationale = (section(r'<DESIGN_RATIONALE>(.*?)</DESIGN_RATIONALE>')
                 or section(r'##\s*(?:Design\s+)?Reasoning\s*\n(.*?)(?=##|\{|$)'))
    block = section(r'<DESIGN>(.*?)</DESIGN>') or section(r'##\s*Design\s+Parameters\s*\n(.*)') or text
    s, e = block.find('{'), block.rfind('}') + 1
    json_str = block[s:e] if s != -1 and e > s else None
    return analysis, rationale, json_str


def _call_llm(system_prompt: str, user_prompt: str, images: List[Any], temperature: float) -> str:
    if _llm_backend is not None:
        if images and _image_analyzer is not None:
            user_prompt = f"[Image Analysis]\n{_image_analyzer(images)}\n\n{user_prompt}"
        text, _tokens, _logprobs = _llm_backend(system_prompt, user_prompt, temperature)
        return text
    _init_genai()
    model = genai.GenerativeModel(_designer_model, system_instruction=system_prompt)
    response = model.generate_content([user_prompt] + list(images),
                                      generation_config=genai.types.GenerationConfig(temperature=temperature))
    return response.text


def run_llm_action_sta(
    action: str,
    context: List[Dict],
    output_dir: str,
    name: str = "design",
    temperature: float = 1.0,
    debug_dir: str = None,
    strategy_idx: int = None,
    random_strategy: bool = True,
) -> Optional[str]:
    """Generate a supersonic transport design via LLM + Gaussian sampling. Returns JSON path or None."""
    if action not in ('gaussain', 'gaussian'):
        raise ValueError(f"Unknown STA action: {action}")
    os.makedirs(output_dir, exist_ok=True)
    ctx_text = _env_format_context(context)
    images = [img for item in context for img in item['images']]

    strategy_name = None
    if strategy_idx is None and random_strategy:
        strategy_idx, strategy_name = gaussain_prompts.sample_strategy()
    elif strategy_idx is not None:
        strategy_idx = strategy_idx % len(gaussain_prompts.GENERATE_STRATEGY_NAMES)
        strategy_name = gaussain_prompts.GENERATE_STRATEGY_NAMES[strategy_idx]
    system_prompt = gaussain_prompts.get_generate_system(strategy_idx)
    user_prompt = gaussain_prompts.get_generate_prompt(ctx_text, strategy_idx)

    text = _call_llm(system_prompt, user_prompt, images, temperature)
    analysis, rationale, json_str = extract_structured_response(text)

    if debug_dir:
        os.makedirs(debug_dir, exist_ok=True)
        files = {'context.txt': ctx_text, 'system_prompt.txt': system_prompt, 'user_prompt.txt': user_prompt,
                 'llm_raw_response.txt': text, 'llm_analysis.txt': analysis, 'llm_rationale.txt': rationale,
                 'strategy.txt': f"Strategy: {strategy_name} (idx={strategy_idx})" if strategy_name else None}
        for fname, content in files.items():
            if content:
                with open(os.path.join(debug_dir, fname), 'w') as f:
                    f.write(content)

    if json_str is None:
        print(f"Error: no JSON found in LLM response: {text[:500]}")
        return None
    try:
        params = json.loads(json_str)
        mean = validate_design(params)
    except (json.JSONDecodeError, KeyError, ValueError) as e:
        print(f"Error: invalid LLM design ({e}). Got: {json_str[:500]}")
        return None
    if debug_dir:
        with open(os.path.join(debug_dir, 'llm_params.json'), 'w') as f:
            json.dump({k: mean[k] for k in DESIGN_KEYS}, f, indent=2)

    return run_action_sta(action, params=mean, out_dir=output_dir, name=name)
