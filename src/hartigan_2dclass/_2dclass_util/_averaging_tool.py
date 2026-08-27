from typing import Any

import cryojax.ndimage as cxim
import equinox as eqx
import jax.numpy as jnp
from cryojax.jax_util import filter_bmap
from cryojax.simulator import BasicImageConfig
from jaxtyping import Array, Complex, Float, Int

from hartigan_2dclass.core import Class2DAverage, Class2DCarry, Class2DData
from hartigan_2dclass.operators import (
    FourierMask,
    LowpassFilter,
    PhaseShiftFFT,
    RotateFFT,
)

from ..jax_util import safe_divide


class Class2DAveraging(eqx.Module):
    """
    Class for computing the class averages of classes in Cryo-EM 2D classification.

    In practice this class computes the right and left hand sides of the following
    equation for each cluster:

    $$ \left(\sum_{i} A_i^* A_i\right) \mu = \sum_{i} A_i^* y_i $$

    Where $A_i$ is the linear operator that applies the CTF and rotation corresponding to
    the assigned angle for image $i$, $y_i$ is the image with CTF applied, and $\mu$ is
    the solution to the equation, i.e., the class average.

    In practice, the operators $A_i^* A_i$ are assumed to be diagonal in Fourier space,
    so the solution is computed by dividing the right hand side by the left hand side.
    """

    n_classes: int

    def __call__(
        self,
        data: Class2DData,
        carry: Class2DCarry,
        rotation_options: dict[str, Any],
        *,
        centers_rhs: bool = False,
        n_images_in_parallel: int = 1,
    ) -> Class2DCarry:
        if data["is_precomputed"]:
            if centers_rhs:
                raise ValueError(
                    "`centers_rhs=True` needs the raw images: re-accumulating the rhs "
                    "at the re-centred shifts means re-applying the adjoint transforms, "
                    "which precomputed data has already baked in at the old shifts. "
                    "Pass raw data (`is_precomputed=False`) to center."
                )
            adj_ctfs2 = data["ctfs"]
            adj_images = data["images_fft"]
        else:
            images_with_ctf = data["ctfs"] * data["images_fft"]
            ctfs_squared = jnp.abs(data["ctfs"]) ** 2

            adj_ctfs2 = _adj_rotate_image_batch(
                ctfs_squared,
                carry["angles"],
                data["image_config"],
                rotation_options=rotation_options,
                n_images_in_parallel=n_images_in_parallel,
            )
            adj_images = _adj_rotate_and_translate_image_batch(
                images_with_ctf,
                carry["angles"],
                carry["shifts"],
                data["image_config"],
                rotation_options=rotation_options,
                n_images_in_parallel=n_images_in_parallel,
            )

        # lhs (sum of adjoint CTF^2) is shift-invariant; the rhs depends on the
        # per-particle shifts, so they are accumulated separately and only the rhs
        # is redone when re-centering.
        lhs = _accumulate_per_class(adj_ctfs2, carry["assignments"], self.n_classes)
        rhs = _accumulate_per_class(adj_images, carry["assignments"], self.n_classes)

        shifts = carry["shifts"]
        if centers_rhs:
            # Fold each class' centre-of-mass into its members' shifts, then
            # RE-ACCUMULATE the rhs at the updated shifts. We must not phase-shift
            # the summed rhs: rotation and translation do not commute, so that
            # would leave rhs != sum_i contribution(i, shift_i) and break the
            # incremental add/remove update. lhs is shift-invariant and reused.
            coms = _class_center_of_mass(lhs, rhs, data["image_config"], data["mask"])
            shifts = shifts + coms[carry["assignments"], ...]
            adj_images = _adj_rotate_and_translate_image_batch(
                images_with_ctf,
                carry["angles"],
                shifts,
                data["image_config"],
                rotation_options=rotation_options,
                n_images_in_parallel=n_images_in_parallel,
            )
            rhs = _accumulate_per_class(adj_images, carry["assignments"], self.n_classes)

        return Class2DCarry(
            class_averages=Class2DAverage(lhs=lhs, rhs=rhs),
            data_indices=carry["data_indices"],
            angles=carry["angles"],
            shifts=shifts,
            assignments=carry["assignments"],
            class_populations=carry["class_populations"],
        )

    def precompute(
        self,
        data: Class2DData,
        carry: Class2DCarry,
        rotation_options: dict[str, Any],
        *,
        n_images_in_parallel: int = 1,
    ) -> Class2DData:
        """Transform raw data into the per-image contributions to a class average.

        Returns a `Class2DData` with `is_precomputed=True`, whose `images_fft` and
        `ctfs` hold the adjoint-transformed quantities that :meth:`__call__` and
        :meth:`update_class` would otherwise recompute on every call. The result
        is tied to ``carry["angles"]``/``carry["shifts"]``: it is only valid while
        those poses hold, and the caller is responsible for updating the rows whose
        poses change (the online Hartigan sweep changes exactly one per step).

        Already-precomputed data is returned unchanged.
        """
        if data["is_precomputed"]:
            return data

        adj_ctfs2 = _adj_rotate_image_batch(
            jnp.abs(data["ctfs"]) ** 2,
            carry["angles"],
            data["image_config"],
            rotation_options=rotation_options,
            n_images_in_parallel=n_images_in_parallel,
        )
        adj_images = _adj_rotate_and_translate_image_batch(
            data["ctfs"] * data["images_fft"],
            carry["angles"],
            carry["shifts"],
            data["image_config"],
            rotation_options=rotation_options,
            n_images_in_parallel=n_images_in_parallel,
        )
        return Class2DData(
            images_fft=adj_images,
            ctfs=adj_ctfs2,
            image_config=data["image_config"],
            mask=data["mask"],
            is_precomputed=True,
        )

    def update_class(
        self,
        data: Class2DData,
        carry: Class2DCarry,
        class_idx: Int[Array, ""],
        rotation_options: dict[str, Any],
        *,
        n_images_in_parallel: int = 1,
    ) -> Class2DCarry:
        """Recompute ``lhs``/``rhs`` for a single class from scratch (local update).

        Only ``class_idx`` is touched; every other class average is passed through
        unchanged. Recomputing the sum over that class' members avoids the float32
        cancellation an incremental add/remove suffers, while doing far less work
        than a full :meth:`__call__` when only one class changed. No re-centering
        is applied (the poses in ``carry`` are used as-is).

        Note: the per-class *sum* is local, but with raw ``data`` the adjoint
        transforms are still computed over all images (dense batching), so calling
        this once per image costs O(n_images^2) transforms. Pass precomputed data
        (:meth:`precompute`) to skip them entirely -- the caller then owns keeping
        those per-image contributions in sync with ``carry``'s poses.
        """
        if data["is_precomputed"]:
            adj_ctfs2 = data["ctfs"]
            adj_images = data["images_fft"]
        else:
            images_with_ctf = data["ctfs"] * data["images_fft"]
            ctfs_squared = jnp.abs(data["ctfs"]) ** 2

            adj_ctfs2 = _adj_rotate_image_batch(
                ctfs_squared,
                carry["angles"],
                data["image_config"],
                rotation_options=rotation_options,
                n_images_in_parallel=n_images_in_parallel,
            )
            adj_images = _adj_rotate_and_translate_image_batch(
                images_with_ctf,
                carry["angles"],
                carry["shifts"],
                data["image_config"],
                rotation_options=rotation_options,
                n_images_in_parallel=n_images_in_parallel,
            )

        cluster_mask = (carry["assignments"] == class_idx)[:, None, None]
        lhs_c = jnp.sum(adj_ctfs2, axis=0, where=cluster_mask)
        rhs_c = jnp.sum(adj_images, axis=0, where=cluster_mask)

        class_averages = eqx.tree_at(
            lambda x: (x.lhs, x.rhs),
            carry["class_averages"],
            replace=(
                carry["class_averages"].lhs.at[class_idx].set(lhs_c),
                carry["class_averages"].rhs.at[class_idx].set(rhs_c),
            ),
        )
        return Class2DCarry(
            class_averages=class_averages,
            data_indices=carry["data_indices"],
            angles=carry["angles"],
            shifts=carry["shifts"],
            assignments=carry["assignments"],
            class_populations=carry["class_populations"],
        )


def _adj_rotate_and_translate_image(
    image_fft: Complex[Array, "y_dim x_dim"],
    angle: Float[Array, ""],
    shift: Float[Array, "2"],
    image_config: BasicImageConfig,
    rotation_options: dict[str, Any],
) -> Complex[Array, "y_dim x_dim"]:
    frequency_grid = image_config.get_frequency_grid(
        physical=False, padding=False, full=False
    )

    shift_op = PhaseShiftFFT(
        offset=shift, frequency_grid=frequency_grid / image_config.pixel_size
    )
    transf_image = shift_op.adj_mv(image_fft)

    rotation_op = RotateFFT(
        angle,
        frequency_grid,
        dtype=transf_image.dtype,
        mode=rotation_options["mode"],
        order=rotation_options["order"],
        cval=rotation_options["cval"],
    )
    transf_image = rotation_op.adj_mv(transf_image)

    return transf_image


_adj_rotate_and_translate_image_vmapped = eqx.filter_vmap(
    _adj_rotate_and_translate_image, in_axes=(0, 0, 0, None, None)
)


def _adj_rotate_and_translate_image_batch(
    images_fft: Complex[Array, "n_images y_dim x_dim"],
    angles: Float[Array, " n_images"],
    shifts: Float[Array, "n_images 2"],
    image_config: BasicImageConfig,
    n_images_in_parallel: int,
    rotation_options: dict[str, Any],
) -> Complex[Array, "n_images y_dim x_dim"]:
    return filter_bmap(
        lambda x: _adj_rotate_and_translate_image_vmapped(
            x[0], x[1], x[2], image_config, rotation_options
        ),
        (images_fft, angles, shifts),
        batch_size=n_images_in_parallel,
    )


def _adj_rotate_image(
    image_fft: Complex[Array, "y_dim x_dim"],
    angle: Float[Array, ""],
    image_config: BasicImageConfig,
    rotation_options: dict[str, Any],
) -> Complex[Array, "y_dim x_dim"]:
    frequency_grid = image_config.get_frequency_grid(
        physical=False, padding=False, full=False
    )
    # `_adj_rotate_image` is only used for CTF^2, which is defined directly in
    # Fourier space and carries no fftshift modulation -- see
    # `RotateFFT.applies_fftshift_phase`.
    rotation_op = RotateFFT(
        angle,
        frequency_grid,
        dtype=image_fft.dtype,
        mode=rotation_options["mode"],
        order=rotation_options["order"],
        cval=rotation_options["cval"],
        applies_fftshift_phase=False,
    )
    transf_image = rotation_op.adj_mv(image_fft)

    return transf_image


_adj_rotate_image_vmapped = eqx.filter_vmap(_adj_rotate_image, in_axes=(0, 0, None, None))


def _adj_rotate_image_batch(
    images_fft: Complex[Array, "n_images y_dim x_dim"],
    angles: Float[Array, " n_images"],
    image_config: BasicImageConfig,
    n_images_in_parallel: int,
    rotation_options: dict[str, Any],
) -> Complex[Array, "n_images y_dim x_dim"]:
    return filter_bmap(
        lambda x: _adj_rotate_image_vmapped(x[0], x[1], image_config, rotation_options),
        (images_fft, angles),
        batch_size=n_images_in_parallel,
    )


@eqx.filter_jit
@eqx.filter_vmap(in_axes=(None, None, 0), out_axes=0)
def _accumulate_over_cluster(
    per_image_contribution: Complex[Array, "n_images y_dim x_dim"],
    assignments: Int[Array, " n_images"],
    cluster_idx: Int[Array, ""],
) -> Complex[Array, "y_dim x_dim"]:
    """Sum a per-image contribution over the members of one cluster.

    An empty cluster sums to zero (``jnp.sum`` over an all-False ``where``).
    """
    cluster_mask = (assignments == cluster_idx)[:, None, None]
    return jnp.sum(per_image_contribution, axis=0, where=cluster_mask)


def _accumulate_per_class(
    per_image_contribution: Complex[Array, "n_images y_dim x_dim"],
    assignments: Int[Array, " n_images"],
    n_classes: int,
) -> Complex[Array, "n_classes y_dim x_dim"]:
    """Accumulate a per-image contribution into each class, one class at a time.

    Called independently for the lhs (adjoint CTF^2, shift-invariant) and the rhs
    (adjoint images, shift-dependent), so re-centering only re-accumulates the rhs.
    """
    return filter_bmap(
        lambda cluster_idx: _accumulate_over_cluster(
            per_image_contribution, assignments, cluster_idx
        ),
        xs=jnp.arange(n_classes),
        batch_size=1,
    )


@eqx.filter_jit
@eqx.filter_vmap(in_axes=(0, 0, None, None), out_axes=0)
def _class_center_of_mass(
    lhs: Complex[Array, "y_dim x_dim"],
    rhs: Complex[Array, "y_dim x_dim"],
    image_config: BasicImageConfig,
    mask: FourierMask,
) -> Float[Array, "2"]:
    """Centre of mass of a class average (empty classes return the origin)."""
    coordinate_grid = image_config.get_coordinate_grid(physical=False)
    class_avg = convert_class_averages_to_array(
        Class2DAverage(lhs=lhs, rhs=rhs),  # mask=mask
    )
    return _compute_image_com(class_avg, coordinate_grid=coordinate_grid)


def _compute_image_com(
    image_fft: Complex[Array, "y_dim x_dim"],
    coordinate_grid: Float[Array, "y_dim x_dim 2"],
) -> Float[Array, "2"]:
    image = jnp.fft.irfftn(image_fft)
    weights = jnp.abs(image)
    weights_mask = jnp.where(weights < 0.2 * weights.max(), 0.0, 1.0)
    weights = weights * weights_mask

    mass = weights.sum() + 1e-8

    x_center = (weights * coordinate_grid[..., 0]).sum() / mass
    y_center = (weights * coordinate_grid[..., 1]).sum() / mass

    return jnp.array([x_center, y_center])


@eqx.filter_jit
def _compute_class_averages(
    class_average: Class2DAverage,
    mask: FourierMask | None,
    lp_filter: LowpassFilter | None,
) -> Complex[Array, "y_dim x_dim"]:
    class_average_array = safe_divide(class_average.rhs, class_average.lhs)
    class_average_array = cxim.enforce_rfftn_self_conjugates(
        class_average_array, shape=class_average_array.shape, mode="real"
    )
    if lp_filter is not None:
        class_average_array = lp_filter(class_average_array)
    if mask is not None:
        class_average_array = mask(class_average_array)
    return class_average_array


def convert_class_averages_to_array(
    class_averages: Class2DAverage,
    *,
    mask: FourierMask | None = None,
    lp_filter: LowpassFilter | None = None,
) -> Complex[Array, "n_classes y_dim x_dim"]:
    if class_averages.lhs.ndim == 3:
        return eqx.filter_vmap(_compute_class_averages, in_axes=(0, None, None))(
            class_averages, mask, lp_filter
        )
    else:
        return _compute_class_averages(class_averages, mask, lp_filter)
