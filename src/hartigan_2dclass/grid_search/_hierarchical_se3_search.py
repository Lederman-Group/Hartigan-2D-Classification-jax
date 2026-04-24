import cryojax.ndimage as cxim
import equinox as eqx
import jax.numpy as jnp
from cryojax.jax_util import filter_bmap
from jaxtyping import Array, Float, Int

from hartigan_2dclass.operators import (
    Rotate,
)

from ._hierarchical_angle_search import (
    _get_best_neighbors,
    _grid_s1,
)
from ._hierarchical_shift_search import HierarchicalShiftSearch


# class AbstractHierarchicalSE3Search(AbstractGridSearch, strict=True):
#     base_res: eqx.AbstractVar[Int[Array, ""]]
#     base_angles: eqx.AbstractVar[Float[Array, " n_base_angles"]]
#     base_indices = eqx.AbstractVar[Int[Array, " n_base_angles"]]
#     n_candidates: eqx.AbstractVar[int]
#     n_rounds: eqx.AbstractVar[int]
#     mask_operator: eqx.AbstractVar[AbstractMask]


#     @abc.abstractmethod
#     def step(
#         self,
#         losses: Float[Array, " n_angles"],
#         curr_ind: Int[Array, " n_angles"],
#         curr_res: Int[Array, ""],
#     ) -> tuple[Int[Array, " n_neighs"], Float[Array, " n_neighs"]]:
#         raise NotImplementedError

#     @abc.abstractmethod
#     def search(
#         self,
#         target_image: Float[Array, "y_dim x_dim"] | Complex[Array, "y_dim x_dim"],
#         ref_image: Float[Array, "y_dim x_dim"] | Complex[Array, "y_dim x_dim"],
#         filter: Any = None,
#     ) -> Float[Array, ""]:
#         raise NotImplementedError


class RealSpaceHierarchicalSE3Search(eqx.Module):
    base_res: Int[Array, ""]
    base_angles: Float[Array, " n_base_angles"]
    base_indices: Int[Array, " n_base_angles"]
    n_candidates: int
    n_rounds: int
    coordinate_grid: Float[Array, " y_dim x_dim 2"]
    shift_search: HierarchicalShiftSearch

    # class specific variables
    coordinate_grid: Float[Array, " y_dim x_dim 2"]

    def __init__(
        self,
        coordinate_grid: Float[Array, " y_dim x_dim 2"],
        shift_search: HierarchicalShiftSearch,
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

    # @override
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

    # @override
    def search(
        self,
        target_image: Float[Array, "y_dim x_dim"],
        ref_image: Float[Array, "y_dim x_dim"],
        *,
        n_angles_in_parallel: int = 1,
        n_shifts_in_parallel: int = 1,
    ) -> tuple[Float[Array, ""], Float[Array, " 2"]]:
        _, correlations = _compute_correlation_batch(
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
            _, correlations = _compute_correlation_batch(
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

        shifts, correlations = _compute_correlation_batch(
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


@eqx.filter_vmap(in_axes=(0, None, None, None, None, None))
def _compute_correlation_at_optimal_shift(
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
def _compute_correlation_batch(
    angles: Float[Array, " n_angles"],
    target_image: Float[Array, "y_dim x_dim"],
    ref_image: Float[Array, "y_dim x_dim"],
    coordinate_grid: Float[Array, " y_dim x_dim 2"],
    shift_search: HierarchicalShiftSearch,
    n_angles_in_parallel: int,
    n_shifts_in_parallel: int,
) -> tuple[Float[Array, " n_angles 2"], Float[Array, " n_angles"]]:
    return filter_bmap(
        lambda x: _compute_correlation_at_optimal_shift(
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
