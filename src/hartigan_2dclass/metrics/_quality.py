"""Per-method quality metrics derived from class averages and populations."""

import numpy as np


def population_entropy(populations: np.ndarray) -> float:
    """Shannon entropy of the cluster-size distribution (nats).

    Maximum value is log(n_classes), reached when all classes are equally
    populated.  Values well below that indicate one or a few dominant classes.
    """
    p = populations / populations.sum()
    p_nonzero = p[p > 0]
    return float(-np.sum(p_nonzero * np.log(p_nonzero)))


def n_sparse_classes(
    populations: np.ndarray,
    threshold_fraction: float = 0.01,
) -> int:
    """Number of classes whose population falls below *threshold_fraction* of
    the total number of particles.

    A high count suggests the solution is degenerate (empty or near-empty
    classes that no longer contribute meaningful averages).

    Parameters
    ----------
    populations:
        Array of length n_classes with the particle count per class.
    threshold_fraction:
        A class is considered sparse if its population is less than
        ``threshold_fraction * total_particles``.  Defaults to 0.01 (1 %).
    """
    threshold = max(1, int(threshold_fraction * populations.sum()))
    return int(np.sum(populations < threshold))


def mean_pairwise_ncc(centroids: np.ndarray) -> float:
    """Mean normalised cross-correlation over all pairs of class averages.

    Computed as the mean of the upper-triangular entries of the Gram matrix of
    L2-normalised, flattened class images.  Values near 0 indicate highly
    distinct classes; values near 1 indicate classes that look nearly identical.

    Parameters
    ----------
    centroids:
        Real-space class averages, shape ``(n_classes, H, W)``.
    """
    n = centroids.shape[0]
    flat = centroids.reshape(n, -1).astype(np.float64)
    norms = np.linalg.norm(flat, axis=1, keepdims=True) + 1e-8
    flat_normed = flat / norms
    gram = flat_normed @ flat_normed.T
    i_upper, j_upper = np.triu_indices(n, k=1)
    return float(gram[i_upper, j_upper].mean())
