"""How to choose the k windows that a person must label.

A strategy sees the pool without its labels: in real life, they do not exist yet.
"""

import numpy as np
from sklearn.cluster import MiniBatchKMeans


def random_choice(model, pool: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    return rng.choice(len(pool), size=k, replace=False)


def diversity(model, pool: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """Make k groups of similar windows and take one window in each group."""
    scaled = (pool - model.mean) / model.std
    groups = MiniBatchKMeans(n_clusters=k, n_init=1, random_state=int(rng.integers(2**31)))
    distances = groups.fit_transform(scaled)
    chosen = {int(distances[:, group].argmin()) for group in range(k)}
    # Two groups can have the same closest window. Then we complete at random.
    others = rng.permutation([i for i in range(len(pool)) if i not in chosen])
    return np.array([*chosen, *others[: k - len(chosen)]], dtype=int)


def uncertainty_then_diversity(model, pool: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """Keep the 2k windows where the model hesitates most, then take k different ones."""
    confidence = model.probabilities(pool).max(axis=1)
    hesitant = np.argsort(confidence)[: 2 * k]
    return hesitant[diversity(model, pool[hesitant], k, rng)]


STRATEGIES = {
    "random": random_choice,
    "diversity": diversity,
    "uncertainty, then diversity": uncertainty_then_diversity,
}
