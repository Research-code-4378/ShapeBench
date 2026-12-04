"""Generate parameter samples using Latin Hypercube Sampling for reals and uniform sampling for discrete."""

import json
import numpy as np
from scipy.stats import qmc
from pathlib import Path
from typing import Any
from functools import reduce


def parse_parameters(data: dict) -> tuple[dict[str, tuple], dict[str, tuple]]:
    """Parse parameter bounds JSON into reals and discrete dictionaries."""
    all_params = data.get("primary_parameters", []) + data.get("secondary_parameters", [])
    
    reals = {}
    discrete = {}
    
    for p in all_params:
        name, ptype = p["name"], p["type"]
        if ptype == "discrete":
            discrete[name] = tuple(p["options"])
        elif ptype == "point":
            # For points, extract varying dimensions (where lower != upper)
            lower, upper = np.array(p["lower"]), np.array(p["upper"])
            varying = np.where(lower != upper)[0]
            for i in varying:
                reals[f"{name}[{i}]"] = (lower[i], upper[i])
            # Store fixed dimensions for reconstruction
            reals[f"__{name}_fixed"] = [(i, lower[i]) for i in range(len(lower)) if i not in varying]
        else:  # real
            reals[name] = (p["lower"], p["upper"])
    
    return reals, discrete


def sample_reals(reals: dict[str, tuple], n_samples: int, seed: int = 42) -> np.ndarray:
    """Generate LHS samples for real parameters, returns (n_samples, d) array."""
    # Filter out metadata keys
    param_names = [k for k in reals if not k.startswith("__")]
    if not param_names:
        return np.empty((n_samples, 0))
    
    bounds = np.array([reals[k] for k in param_names])
    sampler = qmc.LatinHypercube(d=len(param_names), seed=seed)
    unit_samples = sampler.random(n=n_samples)
    return qmc.scale(unit_samples, bounds[:, 0], bounds[:, 1]), param_names


def sample_discrete(discrete: dict[str, tuple], n_samples: int, rng: np.random.Generator) -> tuple[np.ndarray, list]:
    """Uniformly sample indices for discrete parameters."""
    if not discrete:
        return np.empty((n_samples, 0), dtype=int), []
    
    param_names = list(discrete.keys())
    indices = np.column_stack([
        rng.integers(0, len(discrete[k]), size=n_samples) for k in param_names
    ])
    return indices, param_names


def build_sample_dicts(
    real_samples: np.ndarray, real_names: list,
    disc_indices: np.ndarray, disc_names: list,
    discrete: dict[str, tuple], reals: dict[str, tuple]
) -> list[dict[str, Any]]:
    """Combine real and discrete samples into list of parameter dictionaries."""
    n_samples = real_samples.shape[0] if real_samples.size else disc_indices.shape[0]
    
    def make_sample(i: int) -> dict:
        sample = {}
        # Add real parameters
        for j, name in enumerate(real_names):
            if "[" in name:  # Point component
                base_name = name.split("[")[0]
                if base_name not in sample:
                    sample[base_name] = {}
                idx = int(name.split("[")[1].rstrip("]"))
                sample[base_name][idx] = float(real_samples[i, j])
            else:
                sample[name] = float(real_samples[i, j])
        
        # Reconstruct point arrays from components + fixed values
        for key in reals:
            if key.startswith("__") and key.endswith("_fixed"):
                base_name = key[2:-6]  # Strip __ prefix and _fixed suffix
                if base_name in sample:
                    components = sample[base_name]
                    fixed = reals[key]
                    max_idx = max(max(components.keys()), max((f[0] for f in fixed), default=-1))
                    arr = [0.0] * (max_idx + 1)
                    for idx, val in components.items():
                        arr[idx] = float(val)
                    for idx, val in fixed:
                        arr[idx] = float(val)
                    sample[base_name] = arr
        
        # Add discrete parameters
        for j, name in enumerate(disc_names):
            sample[name] = discrete[name][int(disc_indices[i, j])]
        
        return sample
    
    return [make_sample(i) for i in range(n_samples)]


def generate_samples(bounds_path: str | Path, n_samples: int | None = None, seed: int = 42) -> list[dict]:
    """Main function: load bounds, generate samples, return list of parameter dicts."""
    with open(bounds_path) as f:
        data = json.load(f)
    
    n = n_samples or data.get("n_samples", 100)
    reals, discrete = parse_parameters(data)
    
    rng = np.random.default_rng(seed)
    real_samples, real_names = sample_reals(reals, n, seed)
    disc_indices, disc_names = sample_discrete(discrete, n, rng)
    
    return build_sample_dicts(real_samples, real_names, disc_indices, disc_names, discrete, reals)


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python generate_samples.py <bounds_json> [n_samples] [output_json]")
        sys.exit(1)
    
    bounds_path = Path(sys.argv[1])
    n_samples = int(sys.argv[2]) if len(sys.argv) > 2 else None
    output_path = Path(sys.argv[3]) if len(sys.argv) > 3 else None
    
    samples = generate_samples(bounds_path, n_samples)
    
    if output_path:
        with open(output_path, "w") as f:
            json.dump(samples, f, indent=2)
        print(f"Generated {len(samples)} samples -> {output_path}")
    else:
        print(json.dumps(samples[:3], indent=2))  # Preview first 3
        print(f"... ({len(samples)} total samples)")
