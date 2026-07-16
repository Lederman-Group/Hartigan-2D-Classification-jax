import abc
from typing_extensions import override

import cryojax.ndimage as cxim
import equinox as eqx
import jax.numpy as jnp
from cryojax.jax_util import filter_bmap
from jaxtyping import Array, Float, Int

from hartigan_2dclass.operators import Rotate

from ._hierarchical_angle_search import (
    _get_best_neighbors,
    _grid_s1,
)
from ._hierarchical_shift_search import HierarchicalShiftSearch


class AbstractHierarchicalSE3Search(eqx.Module, strict=True):
    base_res: eqx.AbstractVar[Int[Array, ""]]
    base_angles: eqx.AbstractVar[Float[Array, " n_base_angles"]]
    base_indices = eqx.AbstractVar[Int[Array, " n_base_angles"]]
    n_candidates: eqx.AbstractVar[int]
    n_rounds: eqx.AbstractVar[int]
    coordinate_grid: eqx.AbstractVar[Float[Array, " y_dim x_dim 2"]]
    shift_search_area: eqx.AbstractVar[Float[Array, " y_dim x_dim"]]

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
        target_image: Float[Array, "y_dim x_dim"],
        ref_image: Float[Array, "y_dim x_dim"],
        *,
        n_angles_in_parallel: int = 1,
        n_shifts_in_parallel: int = 1,
    ) -> tuple[Float[Array, ""], Float[Array, " 2"]]:
        raise NotImplementedError


class RealSpaceHierarchicalSE3Search(AbstractHierarchicalSE3Search):
    base_res: Int[Array, ""]
    base_angles: Float[Array, " n_base_angles"]
    base_indices: Int[Array, " n_base_angles"]
    n_candidates: int
    n_rounds: int
    coordinate_grid: Float[Array, " y_dim x_dim 2"]
    shift_search_area: Float[Array, " y_dim x_dim"]

    # class specific variables
    shift_search: HierarchicalShiftSearch

    def __init__(
        self,
        coordinate_grid: Float[Array, " y_dim x_dim 2"],
        shift_search: HierarchicalShiftSearch,
        shift_search_area: Float[Array, " y_dim x_dim"],
        base_res: int = 1,
        n_candidates: int = 6,
        n_rounds: int = 5,
    ):
        self.n_candidates = n_candidates
        self.n_rounds = n_rounds
        self.coordinate_grid = coordinate_grid
        self.base_res = jnp.asarray(base_res)
        self.base_angles = jnp.rad2deg(_grid_s1(resol=base_res))
        self.base_indices = jnp.arange(len(self.base_angles))
        self.shift_search = shift_search
        self.shift_search_area = shift_search_area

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
        target_image: Float[Array, "y_dim x_dim"],
        ref_image: Float[Array, "y_dim x_dim"],
        *,
        n_angles_in_parallel: int = 1,
        n_shifts_in_parallel: int = 1,
    ) -> tuple[Float[Array, ""], Float[Array, " 2"]]:
        _, correlations = _compute_correlation_at_optimal_shift_batch_hierarchical(
            self.base_angles,
            target_image,
            ref_image,
            self.coordinate_grid,
            self.shift_search,
            n_angles_in_parallel,
            n_shifts_in_parallel,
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
            _, correlations = _compute_correlation_at_optimal_shift_batch_hierarchical(
                next_angles,
                target_image,
                ref_image,
                self.coordinate_grid,
                self.shift_search,
                n_angles_in_parallel,
                n_shifts_in_parallel,
            )

            next_ind, next_angles = self.step(correlations, next_ind, curr_res)
            curr_res += 1

        shifts, correlations = _compute_correlation_at_optimal_shift_batch_hierarchical(
            next_angles,
            target_image,
            ref_image,
            self.coordinate_grid,
            self.shift_search,
            n_angles_in_parallel,
            n_shifts_in_parallel,
        )
        best_angle = next_angles[correlations.argmax()]
        best_shift = shifts[correlations.argmax()]
        return best_angle, best_shift


class RealSpaceHierarchicaSE3CorrSearch(AbstractHierarchicalSE3Search):
    base_res: Int[Array, ""]
    base_angles: Float[Array, " n_base_angles"]
    base_indices: Int[Array, " n_base_angles"]
    n_candidates: int
    n_rounds: int
    coordinate_grid: Float[Array, " y_dim x_dim 2"]
    shift_search_area: Float[Array, " y_dim x_dim"]

    def __init__(
        self,
        coordinate_grid: Float[Array, " y_dim x_dim 2"],
        shift_search_area: Float[Array, " y_dim x_dim"],
        base_res: int = 1,
        n_candidates: int = 6,
        n_rounds: int = 5,
    ):
        self.n_candidates = n_candidates
        self.n_rounds = n_rounds
        self.coordinate_grid = coordinate_grid
        self.base_res = jnp.asarray(base_res)
        self.base_angles = jnp.rad2deg(_grid_s1(resol=base_res))
        self.base_indices = jnp.arange(len(self.base_angles))
        self.shift_search_area = shift_search_area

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
        target_image: Float[Array, "y_dim x_dim"],
        ref_image: Float[Array, "y_dim x_dim"],
        *,
        n_angles_in_parallel: int = 1,
        n_shifts_in_parallel: int = 1,
    ) -> tuple[Float[Array, ""], Float[Array, " 2"]]:
        _, correlations = _compute_correlation_at_optimal_shift_batch_crosscor(
            self.base_angles,
            target_image,
            ref_image,
            self.shift_search_area,
            self.coordinate_grid,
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
                target_image,
                ref_image,
                self.shift_search_area,
                self.coordinate_grid,
                n_angles_in_parallel,
            )

            next_ind, next_angles = self.step(correlations, next_ind, curr_res)
            curr_res += 1

        shifts, correlations = _compute_correlation_at_optimal_shift_batch_crosscor(
            next_angles,
            target_image,
            ref_image,
            self.shift_search_area,
            self.coordinate_grid,
            n_angles_in_parallel,
        )
        best_angle = next_angles[correlations.argmax()]
        best_shift = shifts[correlations.argmax()]
        return best_angle, best_shift


@eqx.filter_vmap(in_axes=(0, None, None, None, None))
def _compute_correlation_at_optimal_shift_crosscor(
    angle: Float[Array, ""],
    target_image: Float[Array, "y_dim x_dim"],
    ref_image: Float[Array, "y_dim x_dim"],
    shift_search_area: Float[Array, " y_dim x_dim"],
    coordinate_grid: Float[Array, " y_dim x_dim 2"],
) -> tuple[Float[Array, " 2"], Float[Array, ""]]:
    rotated_ref = Rotate(angle, coordinate_grid, ref_image.dtype).mv(ref_image)

    image_shifted_fft = cxim.rfftn(target_image)
    image_ref_fft = cxim.rfftn(rotated_ref)

    cross_corr_image = jnp.abs(cxim.irfftn(image_shifted_fft * image_ref_fft.conj()))
    cross_corr_image /= (
        jnp.linalg.norm(target_image) * jnp.linalg.norm(rotated_ref) + 1e-8
    )
    # cross_corr_image = mask_operator.array * (cross_corr_image + mask_operator.array)

    cross_corr_image = jnp.where(shift_search_area > 1e-3, cross_corr_image, -jnp.inf)

    max_idx_raveled = jnp.argmax(cross_corr_image)
    max_idx = jnp.unravel_index(max_idx_raveled, cross_corr_image.shape)
    optimal_shift = coordinate_grid[max_idx]

    return optimal_shift, cross_corr_image[max_idx]

    # corr = (
    #     jnp.abs(jnp.sum(target_image * rotated_ref))
    #     / jnp.linalg.norm(target_image)
    #     / jnp.linalg.norm(rotated_ref)
    # )
    # return jnp.array([0.0, 0.0]), corr


@eqx.filter_jit
def _compute_correlation_at_optimal_shift_batch_crosscor(
    angles: Float[Array, " n_angles"],
    target_image: Float[Array, "y_dim x_dim"],
    ref_image: Float[Array, "y_dim x_dim"],
    shift_search_area: Float[Array, " y_dim x_dim"],
    coordinate_grid: Float[Array, " y_dim x_dim 2"],
    n_angles_in_parallel: int,
) -> tuple[Float[Array, " n_angles 2"], Float[Array, " n_angles"]]:
    return filter_bmap(
        lambda x: _compute_correlation_at_optimal_shift_crosscor(
            x, target_image, ref_image, shift_search_area, coordinate_grid
        ),
        angles,
        batch_size=n_angles_in_parallel,
    )


@eqx.filter_vmap(in_axes=(0, None, None, None, None, None))
def _compute_correlation_at_optimal_shift_hierarchical(
    angle: Float[Array, ""],
    target_image: Float[Array, "y_dim x_dim"],
    ref_image: Float[Array, "y_dim x_dim"],
    coordinate_grid: Float[Array, " y_dim x_dim 2"],
    shift_search: HierarchicalShiftSearch,
    n_shifts_in_parallel: int,
) -> tuple[Float[Array, " 2"], Float[Array, ""]]:
    rotated_ref = Rotate(angle, coordinate_grid, ref_image.dtype).mv(ref_image)
    optimal_shift, optimal_corr = shift_search.search(
        cxim.fftn(target_image),
        cxim.fftn(rotated_ref),
        n_shifts_in_parallel=n_shifts_in_parallel,
    )

    return optimal_shift, optimal_corr


@eqx.filter_jit
def _compute_correlation_at_optimal_shift_batch_hierarchical(
    angles: Float[Array, " n_angles"],
    target_image: Float[Array, "y_dim x_dim"],
    ref_image: Float[Array, "y_dim x_dim"],
    coordinate_grid: Float[Array, " y_dim x_dim 2"],
    shift_search: HierarchicalShiftSearch,
    n_angles_in_parallel: int,
    n_shifts_in_parallel: int,
) -> tuple[Float[Array, " n_angles 2"], Float[Array, " n_angles"]]:
    return filter_bmap(
        lambda x: _compute_correlation_at_optimal_shift_hierarchical(
            x,
            target_image,
            ref_image,
            coordinate_grid,
            shift_search,
            n_shifts_in_parallel,
        ),
        angles,
        batch_size=n_angles_in_parallel,
    )
