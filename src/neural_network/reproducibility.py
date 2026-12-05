import random

import numpy as np


def set_random_seed(seed: int):
    """Seed Python and NumPy's global random generators and return a Generator.

    Model components also accept explicit seeds. Passing ``seed`` to the
    training function controls batch shuffling independently.
    """
    if not isinstance(seed, (int, np.integer)):
        raise ValueError("seed must be an integer.")
    random.seed(int(seed))
    np.random.seed(int(seed))
    return np.random.default_rng(int(seed))
