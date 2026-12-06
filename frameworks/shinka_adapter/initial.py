"""Design sampler evolved by ShinkaEvolve: proposes a batch of designs within bounds."""

import numpy as np


# EVOLVE-BLOCK-START
def sample_designs(lower, upper, n, rng):
    """Return an (n, d) array of designs with lower <= x <= upper (arrays of shape (d,))."""
    return rng.uniform(lower, upper, size=(n, len(lower)))
# EVOLVE-BLOCK-END


def run_sampler(lower, upper, n, seed):
    rng = np.random.default_rng(seed)
    return np.asarray(sample_designs(np.asarray(lower, dtype=float),
                                     np.asarray(upper, dtype=float), n, rng), dtype=float)
