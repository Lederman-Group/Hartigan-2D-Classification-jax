import abc
from typing import Any

import equinox as eqx
from jaxtyping import Array, Int, PRNGKeyArray

from hartigan_2dclass.core import Class2DCarry, Class2DData


class BaseClassAssignment(eqx.Module, strict=True):
    """Base class for cluster assignment in K-means clustering."""

    n_classes: eqx.AbstractVar[int]

    @abc.abstractmethod
    def __call__(
        self,
        data: Class2DData,
        carry: Class2DCarry,
        rotation_options: dict[str, Any],
        *,
        key: PRNGKeyArray | None = None,
        uncertainty: float = 0.0,
        n_images_in_parallel: int = 1,
        n_classes_in_parallel: int = 1,
    ) -> Int[Array, " n_images"]:
        raise NotImplementedError("Subclasses must implement the __call__ method.")
