import abc
from typing import Any
from typing_extensions import override

import cryojax.ndimage as cxim
import equinox as eqx
import jax.numpy as jnp
from cryojax.jax_util import filter_bmap
from cryojax.simulator import BasicImageConfig
from jaxtyping import Array, Complex, Float, Inexact, Int

from hartigan_2dclass.operators import RotateFFT

from ._hierarchical_angle_search import (
    _get_best_neighbors,
    _grid_s1,
)


class AbstractFourierHierarchicalSE3Search(eqx.Module, strict=True):
    base_res: eqx.AbstractVar[Int[Array, ""]]
    base_angles: eqx.AbstractVar[Float[Array, " n_base_angles"]]
    base_indices = eqx.AbstractVar[Int[Array, " n_base_angles"]]
    n_candidates: eqx.AbstractVar[int]
    n_rounds: eqx.AbstractVar[int]

    @abc.abstractmethod
    def step(
        self,
        losses: Float[Array, " n_angles"],
        curr_ind: Int[Array, " n_angles"],
        curr_res: Int[Array, ""],
    ) -> tuple[Int[Array, " n_neighs"], Float[Array, " n_neighs"]]:
        raise NotImplementedError

    @abc.abstractmethod
    def search(
        self,
        image_fft: Complex[Array, "y_dim x_dim"],
        ctf: Float[Array, "y_dim x_dim"],
        class_average: Complex[Array, "y_dim x_dim"],
        image_config: BasicImageConfig,
        rotation_options: dict[str, Any],
        *,
        n_angles_in_parallel: int = 1,
        n_shifts_in_parallel: int = 1,
    ) -> tuple[Float[Array, ""], Float[Array, " 2"]]:
        raise NotImplementedError


class FourierSpaceHierarchicaSE3CorrSearch(
    AbstractFourierHierarchicalSE3Search, strict=True
):
    base_res: Int[Array, ""]
    base_angles: Float[Array, " n_base_angles"]
    base_indices: Int[Array, " n_base_angles"]
    n_candidates: int
    n_rounds: int
    shift_search_range_in_A: Float[Array, ""]

    def __init__(
        self,
        shift_search_range_in_A: float,
        base_res: int = 1,
        n_candidates: int = 6,
        n_rounds: int = 5,
    ):
        self.n_candidates = n_candidates
        self.n_rounds = n_rounds
        self.base_res = jnp.asarray(base_res)
        self.base_angles = jnp.rad2deg(_grid_s1(resol=base_res))
        self.base_indices = jnp.arange(len(self.base_angles))
        self.shift_search_range_in_A = jnp.asarray(shift_search_range_in_A)

    @override
    def step(
        self,
        losses: Float[Array, " n_angles"],
        curr_ind: Int[Array, " n_angles"],
        curr_res: Int[Array, ""],
    ) -> tuple[
        Int[Array, " n_neighs"],
        Float[Array, " n_neighs"],
    ]:
        next_ind, next_angles = _get_best_neighbors(
            losses, curr_ind, n_candidates=self.n_candidates, curr_res=curr_res
        )
        return next_ind, next_angles

    @override
    def search(
        self,
        image_fft: Complex[Array, "y_dim x_dim"],
        ctf: Float[Array, "y_dim x_dim"],
        class_average: Complex[Array, "y_dim x_dim"],
        image_config: BasicImageConfig,
        rotation_options: dict[str, Any],
        *,
        n_angles_in_parallel: int = 1,
        n_shifts_in_parallel: int = 1,
    ) -> tuple[Float[Array, ""], Float[Array, " 2"]]:
        coordinate_grid = image_config.get_coordinate_grid(physical=True)
        shift_search_area = cxim.Rectangular2DCosineMask(
            coordinate_grid,
            x_width=self.shift_search_range_in_A * 2,
            y_width=self.shift_search_range_in_A * 2,
            rolloff_width=0.1,
        ).get()

        _, correlations = _compute_correlation_at_optimal_shift_batch_crosscor(
            self.base_angles,
            image_fft,
            ctf,
            class_average,
            shift_search_area,
            image_config,
            rotation_options,
            n_angles_in_parallel,
        )

        next_ind, next_angles = _get_best_neighbors(
            correlations,
            self.base_indices,
            n_candidates=self.n_candidates,
            curr_res=self.base_res,
        )
        curr_res = self.base_res + 1

        for i in range(self.n_rounds):
            # jax.debug.print("Number of angles: {n_angles}", n_angles=next_angles.shape)
            # jax.debug.print("Corr shape: {n_angles}", n_angles=correlations.shape)
            _, correlations = _compute_correlation_at_optimal_shift_batch_crosscor(
                next_angles,
                image_fft,
                ctf,
                class_average,
                shift_search_area,
                image_config,
                rotation_options,
                n_angles_in_parallel,
            )

            next_ind, next_angles = self.step(correlations, next_ind, curr_res)
            curr_res += 1

        shifts, correlations = _compute_correlation_at_optimal_shift_batch_crosscor(
            next_angles,
            image_fft,
            ctf,
            class_average,
            shift_search_area,
            image_config,
            rotation_options,
            n_angles_in_parallel,
        )
        best_angle = next_angles[correlations.argmax()]
        best_shift = shifts[correlations.argmax()]
        return best_angle, best_shift


class FourierSpaceHierarchicaSE3NoShiftSearch(
    AbstractFourierHierarchicalSE3Search, strict=True
):
    base_res: Int[Array, ""]
    base_angles: Float[Array, " n_base_angles"]
    base_indices: Int[Array, " n_base_angles"]
    n_candidates: int
    n_rounds: int

    def __init__(
        self,
        base_res: int = 1,
        n_candidates: int = 6,
        n_rounds: int = 5,
    ):
        self.n_candidates = n_candidates
        self.n_rounds = n_rounds
        self.base_res = jnp.asarray(base_res)
        self.base_angles = jnp.rad2deg(_grid_s1(resol=base_res))
        self.base_indices = jnp.arange(len(self.base_angles))

    @override
    def step(
        self,
        losses: Float[Array, " n_angles"],
        curr_ind: Int[Array, " n_angles"],
        curr_res: Int[Array, ""],
    ) -> tuple[
        Int[Array, " n_neighs"],
        Float[Array, " n_neighs"],
    ]:
        next_ind, next_angles = _get_best_neighbors(
            losses, curr_ind, n_candidates=self.n_candidates, curr_res=curr_res
        )
        return next_ind, next_angles

    @override
    def search(
        self,
        image_fft: Complex[Array, "y_dim x_dim"],
        ctf: Float[Array, "y_dim x_dim"],
        class_average: Complex[Array, "y_dim x_dim"],
        image_config: BasicImageConfig,
        rotation_options: dict[str, Any],
        *,
        n_angles_in_parallel: int = 1,
        n_shifts_in_parallel: int = 1,
    ) -> tuple[Float[Array, ""], Float[Array, " 2"]]:
        _, correlations = _compute_correlation_at_zero_shift_batch_crosscor(
            self.base_angles,
            image_fft,
            ctf,
            class_average,
            image_config,
            rotation_options,
            n_angles_in_parallel,
        )

        next_ind, next_angles = _get_best_neighbors(
            correlations,
            self.base_indices,
            n_candidates=self.n_candidates,
            curr_res=self.base_res,
        )
        curr_res = self.base_res + 1

        for i in range(self.n_rounds):
            # jax.debug.print("Number of angles: {n_angles}", n_angles=next_angles.shape)
            # jax.debug.print("Corr shape: {n_angles}", n_angles=correlations.shape)
            _, correlations = _compute_correlation_at_zero_shift_batch_crosscor(
                next_angles,
                image_fft,
                ctf,
                class_average,
                image_config,
                rotation_options,
                n_angles_in_parallel,
            )

            next_ind, next_angles = self.step(correlations, next_ind, curr_res)
            curr_res += 1

        shifts, correlations = _compute_correlation_at_zero_shift_batch_crosscor(
            next_angles,
            image_fft,
            ctf,
            class_average,
            image_config,
            rotation_options,
            n_angles_in_parallel,
        )
        best_angle = next_angles[correlations.argmax()]
        best_shift = shifts[correlations.argmax()]
        return best_angle, best_shift


@eqx.filter_vmap(in_axes=(0, None, None, None, None, None, None))
def _compute_correlation_at_optimal_shift_crosscor(
    angle: Float[Array, ""],
    target_image_fft: Complex[Array, "y_dim x_dim"],
    ctf: Float[Array, "y_dim x_dim"],
    class_average: Complex[Array, "y_dim x_dim"],
    shift_search_area: Float[Array, " y_dim x_dim"],
    image_config: BasicImageConfig,
    rotation_options: dict[str, Any],
) -> tuple[Float[Array, " 2"], Float[Array, ""]]:
    frequency_grid = image_config.get_frequency_grid(
        physical=False, full=True, padding=False
    )
    rotation_op = RotateFFT(
        angle, frequency_grid, class_average.dtype, **rotation_options
    )
    # fourier_filter = BandpassFilter(
    #     frequency_grid_in_angstroms_or_pixels=frequency_grid,
    #     low_frequency_cutoff=jnp.asarray(0.05),
    #     high_frequency_cutoff=jnp.asarray(0.4),
    #     grid_spacing=jnp.asarray(1.0),
    # )
    # fourier_filter = LowpassFilter(
    #     frequency_grid_in_angstroms_or_pixels=frequency_grid,
    #     frequency_cutoff=jnp.asarray(0.25),
    #     grid_spacing=jnp.asarray(1.0),
    # )
    # rot_class_average = cxim.fftn(
    #     cxim.pad_to_shape(cxim.ifftn(class_average), shape=image_config.padded_shape)
    # )
    # rot_class_average = rotation_op.mv(rot_class_average)
    # rot_class_average = cxim.fftn(
    #     cxim.crop_to_shape(cxim.ifftn(rot_class_average), shape=image_config.shape)
    # )
    rot_class_average = rotation_op.mv(class_average)

    rot_class_average = rot_class_average * ctf

    cross_corr_image = jnp.abs(
        cxim.ifftn(target_image_fft * rot_class_average.conj())  # * fourier_filter.get())
    )

    mult_factor = target_image_fft.shape[0]
    cross_corr_image *= mult_factor**2 / (
        jnp.linalg.norm(target_image_fft) * jnp.linalg.norm(rot_class_average) + 1e-8
    )

    cross_corr_image = jnp.where(shift_search_area > 1e-3, cross_corr_image, -jnp.inf)

    max_idx_raveled = jnp.argmax(cross_corr_image)
    max_idx = jnp.unravel_index(max_idx_raveled, cross_corr_image.shape)

    coordinate_grid = image_config.get_coordinate_grid(physical=True)
    optimal_shift = coordinate_grid[max_idx]

    return optimal_shift, cross_corr_image[max_idx]


@eqx.filter_jit
def _compute_correlation_at_optimal_shift_batch_crosscor(
    angles: Float[Array, " n_angles"],
    target_image: Float[Array, "y_dim x_dim"],
    ref_image: Float[Array, "y_dim x_dim"],
    ctf: Inexact[Array, "y_dim x_dim"] | None,
    shift_search_area: Float[Array, " y_dim x_dim"],
    image_config: BasicImageConfig,
    rotation_options: dict[str, Any],
    n_angles_in_parallel: int,
) -> tuple[Float[Array, " n_angles 2"], Float[Array, " n_angles"]]:
    return filter_bmap(
        lambda x: _compute_correlation_at_optimal_shift_crosscor(
            x,
            target_image,
            ref_image,
            ctf,
            shift_search_area,
            image_config,
            rotation_options,
        ),
        angles,
        batch_size=n_angles_in_parallel,
    )


@eqx.filter_vmap(in_axes=(0, None, None, None, None, None))
def _compute_correlation_at_zero_shift_crosscor(
    angle: Float[Array, ""],
    target_image_fft: Complex[Array, "y_dim x_dim"],
    ctf: Float[Array, "y_dim x_dim"],
    class_average: Complex[Array, "y_dim x_dim"],
    image_config: BasicImageConfig,
    rotation_options: dict[str, Any],
) -> tuple[Float[Array, " 2"], Float[Array, ""]]:
    frequency_grid = image_config.get_frequency_grid(
        physical=False, full=True, padding=False
    )
    rotation_op = RotateFFT(
        angle, frequency_grid, class_average.dtype, **rotation_options
    )
    # rot_class_average_fft = cxim.fftn(
    #     cxim.pad_to_shape(cxim.ifftn(class_average), shape=image_config.padded_shape)
    # )
    # rot_class_average_fft = rotation_op.mv(rot_class_average_fft)
    # rot_class_average_fft = cxim.fftn(
    #     cxim.crop_to_shape(cxim.ifftn(rot_class_average_fft), shape=image_config.shape)
    # )
    rot_class_average_fft = rotation_op.mv(class_average)
    rot_class_average_fft = rot_class_average_fft * ctf

    rot_class_average = cxim.ifftn(rot_class_average_fft)
    target_image = cxim.ifftn(target_image_fft)

    num = jnp.abs(jnp.sum(rot_class_average * target_image))
    den = jnp.linalg.norm(rot_class_average) * jnp.linalg.norm(target_image) + 1e-8
    return jnp.array([0.0, 0.0]), num / den


@eqx.filter_jit
def _compute_correlation_at_zero_shift_batch_crosscor(
    angles: Float[Array, " n_angles"],
    target_image: Float[Array, "y_dim x_dim"],
    ref_image: Float[Array, "y_dim x_dim"],
    ctf: Inexact[Array, "y_dim x_dim"] | None,
    image_config: BasicImageConfig,
    rotation_options: dict[str, Any],
    n_angles_in_parallel: int,
) -> tuple[Float[Array, " n_angles 2"], Float[Array, " n_angles"]]:
    return filter_bmap(
        lambda x: _compute_correlation_at_zero_shift_crosscor(
            x,
            target_image,
            ref_image,
            ctf,
            image_config,
            rotation_options,
        ),
        angles,
        batch_size=n_angles_in_parallel,
    )
