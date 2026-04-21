"""Metrics that compare two sets of cluster assignments against each other."""

import numpy as np
import sklearn.metrics as sk_metrics


def normalized_mutual_info(
    labels_a: np.ndarray,
    labels_b: np.ndarray,
) -> float:
    """Normalized Mutual Information between two cluster-assignment vectors.

    Symmetric; range [0, 1] where 1 means identical partitions.
    Uses the arithmetic-mean normalisation (sklearn default).
    """
    return float(sk_metrics.normalized_mutual_info_score(labels_a, labels_b))


def adjusted_rand_index(
    labels_a: np.ndarray,
    labels_b: np.ndarray,
) -> float:
    """Adjusted Rand Index between two cluster-assignment vectors.

    Symmetric; range [-1, 1] where 1 means identical partitions and 0 is the
    expected value for random assignments. Corrects for chance unlike plain RI.
    """
    return float(sk_metrics.adjusted_rand_score(labels_a, labels_b))
