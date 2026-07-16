import abc
from typing import Any
from typing_extensions import override

import cryojax.ndimage as cxim
import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Complex, Float, Int

from hartigan_2dclass.operators import (
    AbstractMask,
    FourierMask,
    RealMask,
    Rotate,
    RotateFFT,
)

from ._base_grid_search import AbstractGridSearch


class AbstractHierarchicalAngleSearch(AbstractGridSearch, strict=True):
    base_res: eqx.AbstractVar[Int[Array, ""]]
    base_angles: eqx.AbstractVar[Float[Array, " n_base_angles"]]
    base_indices = eqx.AbstractVar[Int[Array, " n_base_angles"]]
    n_candidates: eqx.AbstractVar[int]
    n_rounds: eqx.AbstractVar[int]
    mask_operator: eqx.AbstractVar[AbstractMask]

    @abc.abstractmethod
    def loss_fn(
        self,
        angle: Float[Array, ""],
        x_target: Float[Array, " y_dim x_dim"] | Complex[Array, " y_dim x_dim"],
        x_ref: Float[Array, " y_dim x_dim"] | Complex[Array, " y_dim x_dim"],
        filter: Any,
    ) -> Float[Array, ""]:
        raise NotImplementedError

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
        target_image: Float[Array, "y_dim x_dim"] | Complex[Array, "y_dim x_dim"],
        ref_image: Float[Array, "y_dim x_dim"] | Complex[Array, "y_dim x_dim"],
        filter: Any = None,
    ) -> Float[Array, ""]:
        raise NotImplementedError


class RealSpaceHierarchicalAngleSearch(AbstractHierarchicalAngleSearch, strict=True):
    base_res: Int[Array, ""]
    base_angles: Float[Array, " n_base_angles"]
    base_indices: Int[Array, " n_base_angles"]
    n_candidates: int
    n_rounds: int
    coordinate_grid: Float[Array, " y_dim x_dim 2"]
    mask_operator: RealMask

    # class specific variables
    coordinate_grid: Float[Array, " y_dim x_dim 2"]

    def __init__(
        self,
        coordinate_grid: Float[Array, " y_dim x_dim 2"],
        mask_operator: RealMask,
        base_res: int = 1,
        n_candidates: int = 6,
        n_rounds: int = 5,
    ):
        self.n_candidates = n_candidates
        self.n_rounds = n_rounds
        self.mask_operator = mask_operator
        self.coordinate_grid = coordinate_grid
        self.base_res = jnp.asarray(base_res)
        self.base_angles = jnp.rad2deg(_grid_s1(resol=base_res))
        self.base_indices = jnp.arange(len(self.base_angles))

    @override
    def loss_fn(
        self,
        angle: Float[Array, ""],
        x_target: Float[Array, " y_dim x_dim"],
        x_ref: Float[Array, " y_dim x_dim"],
        filter: Any,
    ) -> Float[Array, ""]:
        if filter is None:
            filter = jnp.ones_like(x_ref)

        rotation_op = Rotate(angle, self.coordinate_grid, x_ref.dtype)

        x_ref_rot = self.mask_operator(filter * rotation_op.mv(x_ref))
        x_target_masked = self.mask_operator(x_target)

        num = jnp.abs(jnp.sum(x_target_masked * x_ref_rot))
        denom = jnp.linalg.norm(x_target_masked) * jnp.linalg.norm(x_ref_rot)

        # x_target_fft = cxim.fftn(x_target_masked)
        # x_ref_fft = cxim.fftn(x_ref_rot)

        # crosscorr = x_target_fft * jnp.conj(x_ref_fft)
        # num = jnp.abs((cxim.ifftn(crosscorr))).max()
        # denom = jnp.sqrt(
        #     jnp.sum(jnp.abs(x_target_fft) ** 2) * jnp.sum(jnp.abs(x_ref_fft) ** 2)
        # )

        return num / denom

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
        filter: Any = None,
    ) -> Float[Array, ""]:
        loss_fn = eqx.filter_vmap(self.loss_fn, in_axes=(0, None, None, None))
        losses = loss_fn(
            self.base_angles,
            target_image,
            ref_image,
            filter,
        )

        next_ind, next_angles = _get_best_neighbors(
            losses,
            self.base_indices,
            n_candidates=self.n_candidates,
            curr_res=self.base_res,
        )
        curr_res = self.base_res + 1
        for i in range(self.n_rounds):
            losses = loss_fn(
                next_angles,
                target_image,
                ref_image,
                filter,
            )

            next_ind, next_angles = self.step(losses, next_ind, curr_res)
            curr_res += 1

        losses = loss_fn(
            next_angles,
            target_image,
            ref_image,
            filter,
        )
        best_angle = next_angles[losses.argmax()]
        return best_angle


class FourierSpaceHierarchicalAngleSearch(AbstractHierarchicalAngleSearch, strict=True):
    base_res: Int[Array, ""]
    base_angles: Float[Array, " n_base_angles"]
    base_indices: Int[Array, " n_base_angles"]
    n_candidates: int
    n_rounds: int
    frequency_grid: Float[Array, " y_dim x_dim 2"]
    mask_operator: FourierMask

    # class specific variables
    frequency_grid: Float[Array, " y_dim x_dim 2"]

    def __init__(
        self,
        frequency_grid: Float[Array, " y_dim x_dim 2"],
        mask_operator: FourierMask,
        base_res: int = 1,
        n_candidates: int = 6,
        n_rounds: int = 5,
    ):
        self.n_candidates = n_candidates
        self.n_rounds = n_rounds
        self.mask_operator = mask_operator
        self.frequency_grid = frequency_grid
        self.base_res = jnp.asarray(base_res)
        self.base_angles = jnp.rad2deg(_grid_s1(resol=base_res))
        self.base_indices = jnp.arange(len(self.base_angles))

    @override
    def loss_fn(
        self,
        angle: Float[Array, ""],
        x_target: Complex[Array, " y_dim x_dim"],
        x_ref: Complex[Array, " y_dim x_dim"],
        filter: Any,
    ) -> Float[Array, ""]:
        """
        Compute the loss for a given rotation angle by rotating the reference image.

        **Arguments:**
        - `angle`:
            The rotation angle in degrees.
        - `x_target`:
            The target image in Fourier space.
        - `x_ref`:
            The reference image in Fourier space.
        """
        if filter is None:
            filter = jnp.ones_like(x_ref)

        rotation_op = RotateFFT(angle, self.frequency_grid, x_ref.dtype)

        x_ref_rot = self.mask_operator(filter * rotation_op.mv(x_ref))
        x_target_masked = self.mask_operator(x_target)

        return _max_cross_correlation_loss(x_target_masked, x_ref_rot)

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
        target_image: Complex[Array, "y_dim x_dim"],
        ref_image: Complex[Array, "y_dim x_dim"],
        filter: Any = None,
    ) -> Float[Array, ""]:
        loss_fn = eqx.filter_vmap(self.loss_fn, in_axes=(0, None, None, None))
        losses = loss_fn(
            self.base_angles,
            target_image,
            ref_image,
            filter,
        )

        next_ind, next_angles = _get_best_neighbors(
            losses,
            self.base_indices,
            n_candidates=self.n_candidates,
            curr_res=self.base_res,
        )
        curr_res = self.base_res + 1
        for i in range(self.n_rounds):
            losses = loss_fn(
                next_angles,
                target_image,
                ref_image,
                filter,
            )

            next_ind, next_angles = self.step(losses, next_ind, curr_res)
            curr_res += 1

        losses = loss_fn(
            next_angles,
            target_image,
            ref_image,
            filter,
        )
        best_angle = next_angles[losses.argmax()]
        return best_angle


def _correlation_loss(
    image1: Float[Array, " y_dim x_dim"] | Complex[Array, " y_dim x_dim"],
    image2: Float[Array, " y_dim x_dim"] | Complex[Array, " y_dim x_dim"],
) -> Float[Array, ""]:
    num = jnp.abs(jnp.sum(image1 * image2))
    denom = jnp.linalg.norm(image1) * jnp.linalg.norm(image2)
    return num / denom


def _max_cross_correlation_loss(
    image1_fft: Complex[Array, " y_dim x_dim"], image2_fft: Complex[Array, " y_dim x_dim"]
) -> Float[Array, ""]:
    crosscorr = image1_fft * jnp.conj(image2_fft)
    num = jnp.abs((cxim.ifftn(crosscorr))).max()
    denom = jnp.sqrt(
        jnp.sum(jnp.abs(image1_fft) ** 2) * jnp.sum(jnp.abs(image2_fft) ** 2)
    )
    return num / denom


# Angle grid utils
#
#
def _grid_s1(resol: int | Int[Array, ""]) -> Float[Array, " n_angles"]:
    Npix = 6 * 2**resol
    dt = 2 * jnp.pi / Npix
    grid = jnp.arange(Npix) * dt + dt / 2
    return grid


def _get_neight_at_next_res(
    curr_ind: Int[Array, " n_ind"], curr_res: Int[Array, ""]
) -> tuple[Int[Array, " n_ind 2"], Float[Array, " n_ind 2"]]:
    n_angles = 6 * 2 ** (curr_res + 1)
    angles_per_bin = 2 * jnp.pi / n_angles

    next_ind = jnp.stack((curr_ind * 2, curr_ind * 2 + 1), axis=1)
    next_ind = jnp.where(next_ind < 0, next_ind + n_angles, next_ind)
    next_angles = next_ind * angles_per_bin + angles_per_bin / 2

    return next_ind, jnp.rad2deg(next_angles)


def _get_best_neighbors(
    correlations: Float[Array, " n_angles"],
    angle_indices: Int[Array, " n_angles"],
    n_candidates: int,
    curr_res: Int[Array, ""],
) -> tuple[Int[Array, " n_neighs"], Float[Array, " n_neighs"]]:
    _, top_k_ind = jax.lax.top_k(correlations, n_candidates)
    best_indices = angle_indices[top_k_ind]
    next_indices, next_angles = _get_neight_at_next_res(best_indices, curr_res)
    return next_indices.flatten(), next_angles.flatten()
