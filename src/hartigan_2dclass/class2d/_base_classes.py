from typing import Literal

import equinox as eqx
from cryojax.simulator import BasicImageConfig
from jaxtyping import Array, Float, PRNGKeyArray

from hartigan_2dclass.grid_search import FourierSpaceHierarchicalAngleSearch
from hartigan_2dclass.operators import FourierMask


class Abstract2DClass(eqx.Module):
    max_iters: eqx.AbstractVar[int]
    batch_size_per_class: eqx.AbstractVar[int]
    n_classes: eqx.AbstractVar[int]
    angle_grid_search: FourierSpaceHierarchicalAngleSearch

    def fit(
        self,
        key: PRNGKeyArray,
        images: Float[Array, "n_images y_dim x_dim"],
        ctfs: Float[Array, "n_images y_dim x_dim"],
        mask_operator: FourierMask,
        image_config: BasicImageConfig,
        init_method: Literal["kmeans++", "random centers", "random partition"],
        *,
        n_images_in_parallel: int = 1,
    ):
        raise NotImplementedError
