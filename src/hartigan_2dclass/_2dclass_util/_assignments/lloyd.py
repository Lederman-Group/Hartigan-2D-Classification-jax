from typing import Any
from typing_extensions import override

import equinox as eqx
import jax.numpy as jnp
import jax.random as jr
from cryojax.jax_util import filter_bmap
from cryojax.simulator import BasicImageConfig
from jaxtyping import Array, Complex, Float, Int, PRNGKeyArray

from hartigan_2dclass.core import Class2DAverage, Class2DCarry, Class2DData
from hartigan_2dclass.operators import FourierMask

from .._grid_search import AbstractHierarchicalSE3Search, LloydHierarchicalSE3Search
from .base_assignment import BaseClassAssignment


class LloydClassAssignment(BaseClassAssignment):
    """Class for assigning clusters in K-means clustering using Lloyd's algorithm."""

    n_classes: int

    @override
    def __call__(
        self,
        data: Class2DData,
        carry: Class2DCarry,
        grid_search: AbstractHierarchicalSE3Search,
        rotation_options: dict[str, Any],
        *,
        key: PRNGKeyArray | None = None,
        uncertainty: float = 0.0,
        n_images_in_parallel: int = 1,
        n_classes_in_parallel: int = 1,
        n_angles_in_parallel: int = 1,
    ) -> Class2DCarry:
        assert isinstance(grid_search, LloydHierarchicalSE3Search), (
            "LloydClassAssignment requires a LloydHierarchicalSE3Search"
            " instance for grid_search, "
            f"but got {type(grid_search).__name__} instead."
        )
        return _compute_lloyd_assignments(
            images_fft=data["images_fft"],
            ctfs=data["ctfs"],
            angles=carry["angles"],
            shifts=carry["shifts"],
            class_averages=carry["class_averages"],
            image_config=data["image_config"],
            mask=data["mask"],
            grid_search=grid_search,
            rotation_options=rotation_options,
            key=key,
            uncertainty=uncertainty,
            n_images_in_parallel=n_images_in_parallel,
            n_classes_in_parallel=n_classes_in_parallel,
            n_angles_in_parallel=n_angles_in_parallel,
        )


@eqx.filter_vmap(in_axes=(None, None, 0, None, None, None, None, None))
def _run_grid_search(
    image_fft: Complex[Array, "y_dim x_dim"],
    ctf: Float[Array, "y_dim x_dim"],
    class_average: Class2DAverage,
    image_config: BasicImageConfig,
    mask: FourierMask,
    grid_search: LloydHierarchicalSE3Search,
    rotation_options: dict[str, Any],
    n_angles_in_parallel: int,
) -> tuple[Float[Array, ""], Float[Array, ""], Float[Array, " 2"]]:
    return grid_search.search(
        image_fft,
        ctf,
        class_average,
        image_config,
        rotation_options,
        mask,
        n_angles_in_parallel=n_angles_in_parallel,
    )


@eqx.filter_vmap(in_axes=(0, 0, None, None, None, None, None, None, None))
def _compute_distance_batch_class(
    image_fft: Complex[Array, "y_dim x_dim"],
    ctf: Float[Array, "y_dim x_dim"],
    class_averages: Complex[Array, "n_classes y_dim x_dim"],
    image_config: BasicImageConfig,
    mask: FourierMask,
    grid_search: LloydHierarchicalSE3Search,
    rotation_options: dict[str, Any],
    n_classes_in_parallel: int,
    n_angles_in_parallel: int,
) -> tuple[
    Float[Array, " n_classes"], Float[Array, " n_classes"], Float[Array, " n_classes 2"]
]:
    return filter_bmap(
        lambda x: _run_grid_search(
            image_fft,
            ctf,
            x[0],
            image_config,
            mask,
            rotation_options,
            n_angles_in_parallel,
        ),
        xs=class_averages,
        batch_size=n_classes_in_parallel,
    )


@eqx.filter_jit
def _compute_lloyd_assignments(
    images_fft: Complex[Array, "n_images y_dim x_dim"],
    ctfs: Float[Array, "n_images y_dim x_dim"],
    class_averages: Complex[Array, "n_classes y_dim x_dim"],
    image_config: BasicImageConfig,
    mask: FourierMask,
    grid_search: LloydHierarchicalSE3Search,
    rotation_options: dict[str, Any],
    *,
    key: PRNGKeyArray | None = None,
    uncertainty: float = 0.0,
    n_images_in_parallel: int,
    n_classes_in_parallel: int,
    n_angles_in_parallel: int,
) -> tuple[
    Int[Array, " n_images"], Float[Array, " n_images"], Float[Array, " n_images 2"]
]:
    lloyd_loss, angles, shifts = filter_bmap(
        lambda x: _compute_distance_batch_class(
            x[0],
            x[1],
            class_averages,
            image_config,
            mask,
            grid_search,
            rotation_options,
            n_classes_in_parallel,
            n_angles_in_parallel,
        ),
        xs=(images_fft, ctfs),
        batch_size=n_images_in_parallel,
    )
    if key is None or uncertainty == 0.0:
        new_assignments = jnp.argmin(lloyd_loss, axis=1)
    else:
        # Soft assignment: normalize distances to [0, 1] per image, then divide by
        # uncertainty. This makes uncertainty dimensionless: ~0.1 is peaked (near
        # argmin), ~1 is moderate spread, >>1 is nearly uniform.
        loss_min = lloyd_loss.min(axis=1, keepdims=True)
        loss_shifted = lloyd_loss - loss_min
        spread = loss_shifted.max(axis=1, keepdims=True)
        safe_spread = jnp.where(spread > 1e-12, spread, 1.0)
        logits = -loss_shifted / (safe_spread * uncertainty)
        new_assignments = jr.categorical(key, logits)

    n_images = new_assignments.shape[0]
    new_angles = angles[jnp.arange(n_images), new_assignments]
    new_shifts = shifts[jnp.arange(n_images), new_assignments]
    return new_assignments, new_angles, new_shifts
