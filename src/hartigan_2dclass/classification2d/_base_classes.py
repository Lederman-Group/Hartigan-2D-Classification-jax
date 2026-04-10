from typing import Literal

import equinox as eqx
from jaxtyping import Array, Float, PRNGKeyArray

from ._grid_search import AngleGridSearch
from ._mask import MaskOperator


class BaseClassAssignment(eqx.Module):
    """Base class for cluster assignment in K-means clustering."""

    frequency_grid: eqx.AbstractVar[Float[Array, "y_dim x_dim 2"]]
    mask_operator: eqx.AbstractVar[MaskOperator]


class Abstract2DClass(eqx.Module):
    max_iters: eqx.AbstractVar[int]
    batch_size_per_class: eqx.AbstractVar[int]
    n_classes: eqx.AbstractVar[int]
    angle_grid_search: AngleGridSearch

    def fit(
        self,
        key: PRNGKeyArray,
        images: Float[Array, "n_images y_dim x_dim"],
        ctfs: Float[Array, "n_images y_dim x_dim"],
        mask_operator: MaskOperator,
        init_method: Literal["kmeans++", "random", "random partition"],
        *,
        n_images_in_parallel: int = 1,
    ):
        raise NotImplementedError
