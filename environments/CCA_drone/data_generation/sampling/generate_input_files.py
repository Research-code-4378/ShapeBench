"""Generate input JSON files from samples by applying values to a template."""

import json
from pathlib import Path
from copy import deepcopy


def load_json(path: str | Path) -> dict | list:
    with open(path) as f:
        return json.load(f)


def apply_sample_to_template(template: dict, sample: dict, sample_idx: int) -> dict:
    """Replace template input values with corresponding sample values."""
    result = deepcopy(template)
    for inp in result.get("inputs", []):
        if inp.get("type") == "file_path":
            inp["value"] = f"design_{sample_idx}.stl"
        elif inp.get("name") in sample:
            inp["value"] = sample[inp["name"]]
    return result


def generate_input_files(template_path: str | Path, samples_path: str | Path, output_dir: str | Path) -> list[Path]:
    """Generate parameter_sample_N.json files for each sample."""
    template = load_json(template_path)
    samples = load_json(samples_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    output_paths = []
    for i, sample in enumerate(samples):
        result = apply_sample_to_template(template, sample, i)
        out_path = output_dir / f"parameter_sample_{i}.json"
        with open(out_path, "w") as f:
            json.dump(result, f, indent=4)
        output_paths.append(out_path)
    
    return output_paths


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 4:
        print("Usage: python generate_input_files.py <template_json> <samples_json> <output_dir>")
        sys.exit(1)
    
    template_path, samples_path, output_dir = sys.argv[1:4]
    paths = generate_input_files(template_path, samples_path, output_dir)
    print(f"Generated {len(paths)} input files in {output_dir}")
