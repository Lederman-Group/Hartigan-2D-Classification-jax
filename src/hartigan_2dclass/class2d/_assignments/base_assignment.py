import abc

import equinox as eqx
from cryojax.simulator import BasicImageConfig
from jaxtyping import Array, Int, PRNGKeyArray

from hartigan_2dclass.operators import FourierMask

from .._utility_classes import Class2DCarry, Class2DData


class BaseClassAssignment(eqx.Module, strict=True):
    """Base class for cluster assignment in K-means clustering."""

    n_classes: eqx.AbstractVar[int]

    @abc.abstractmethod
    def __call__(
        self,
        data: Class2DData,
        carry: Class2DCarry,
        image_config: BasicImageConfig,
        mask: FourierMask,
        *,
        key: PRNGKeyArray | None = None,
        uncertainty: float = 0.0,
        n_images_in_parallel: int = 1,
        n_classes_in_parallel: int = 1,
    ) -> Int[Array, " n_images"]:
        raise NotImplementedError("Subclasses must implement the __call__ method.")
