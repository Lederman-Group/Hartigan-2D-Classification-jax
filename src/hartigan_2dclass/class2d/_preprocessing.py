import math

import cryojax.ndimage as cxim
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from cryojax.jax_util import filter_bmap, NDArrayLike
from cryojax.simulator import BasicImageConfig, ContrastTransferTheory, EulerAnglePose
from cryospax import RelionParticleDataset
from jaxtyping import Array, Float
from tqdm import tqdm

from hartigan_2dclass.operators import FourierMask, PhaseShiftFFT

from ._utility_classes import Class2DData


class DatasetPreprocessor(eqx.Module):
    mask_radius_fraction: float
    mask_rolloff_width: float
    window_dataset: bool
    window_inner_radius: float
    window_outer_radius: float
    padding_factor: float
    centers_particles: bool

    def __init__(
        self,
        mask_radius_fraction=0.95,
        mask_rolloff_width=0.1,
        window_dataset=True,
        window_inner_radius=0.85,
        window_outer_radius=0.99,
        padding_factor=2.0,
        centers_particles=False,
    ):
        self.mask_radius_fraction = mask_radius_fraction
        self.mask_rolloff_width = mask_rolloff_width
        self.window_dataset = window_dataset
        self.window_inner_radius = window_inner_radius
        self.window_outer_radius = window_outer_radius
        self.padding_factor = padding_factor
        self.centers_particles = centers_particles

    def compute_whitening_filter(
        self,
        relion_dataset: RelionParticleDataset,
        *,
        n_images_in_parallel: int,
    ) -> Float[Array, "y_dim x_dim"]:
        return _compute_whitening_filter(
            relion_dataset=relion_dataset,
            n_images_in_parallel=n_images_in_parallel,
        )

    def extract_data(
        self,
        relion_dataset: RelionParticleDataset,
        indices: NDArrayLike,
        downsample_box_size: int | None,
        whitening_filter: Float[Array, "y_dim x_dim"] | None,
        *,
        n_images_in_parallel: int,
    ) -> Class2DData:
        image_config = relion_dataset.parameter_file[0]["image_config"]
        relion_stack = relion_dataset[np.asarray(indices).astype(int)]

        images = jnp.asarray(relion_stack["images"])

        # (optional) Center Particles
        if self.centers_particles:
            images = center_particle_stack(
                images,
                relion_stack["parameters"]["pose"],
                image_config,
                n_images_in_parallel=n_images_in_parallel,
            )

        # Downsample images if requested
        if downsample_box_size is not None:
            images, image_config, whitening_filter = _downsample_images(
                images,
                image_config,
                target_box_size=downsample_box_size,
                whitening_filter=whitening_filter,
                n_images_in_parallel=n_images_in_parallel,
            )

        original_shape = image_config.shape

        # Prepare for padding
        image_config = BasicImageConfig(
            shape=(
                int(image_config.shape[0] * self.padding_factor),
                int(image_config.shape[1] * self.padding_factor),
            ),
            pixel_size=image_config.pixel_size,
            voltage_in_kilovolts=image_config.voltage_in_kilovolts,
            precompute_mode="all",
        )

        # Pad images
        images = jax.vmap(cxim.pad_to_shape, in_axes=(0, None))(
            images, image_config.shape
        )

        # Pad whitening filter
        if whitening_filter is not None:
            whitening_filter = cxim.fftn(
                cxim.pad_to_shape(cxim.ifftn(whitening_filter), image_config.shape)
            ).real

        # Compute CTFs with padded shape
        ctfs = _compute_ctf(
            relion_stack["parameters"]["transfer_theory"],
            image_config,
            n_images_in_parallel,
        )

        # Corner mask used during 2D Classification
        coordinate_grid = image_config.get_coordinate_grid(physical=False)
        mask_class2d = FourierMask(
            cxim.CircularCosineMask(
                coordinate_grid,
                radius=original_shape[0] // 2,
                rolloff_width=self.mask_rolloff_width,
            ).get()
        )

        # Whiten images and CTF, and apply Gaussian Normalization to the images
        if whitening_filter is not None:
            images_fft = cxim.fftn(images, axes=(-2, -1)) * whitening_filter[None, ...]
            images = _normalize_image_stack(
                cxim.ifftn(images_fft, axes=(-2, -1)),
                image_config,
                original_shape,
            )
            ctfs = whitening_filter[None, ...] * ctfs

        else:
            images = _normalize_image_stack(images, image_config, original_shape)

        # Reproducing masking done in CryoSPARC
        # Window the dataset
        if self.window_dataset:
            mask_windowing = cxim.CircularCosineMask(
                image_config.get_coordinate_grid(physical=False),
                radius=original_shape[0] // 2 * 0.85,
                rolloff_width=original_shape[0] // 2 * (0.99 - 0.85),
            )
            images = images * mask_windowing.get()[None, ...]

        # Compute Fourier transforms
        images_fft = cxim.fftn(images, axes=(-2, -1))

        # Remove DC component
        images_fft = images_fft.at[:, 0, 0].set(0.0)

        # if whitening_filter is not None:
        # import matplotlib.pyplot as plt
        # plt.imshow(whitening_filter)

        return Class2DData(
            images_fft=images_fft,
            ctfs=ctfs,
            image_config=image_config,
            mask=mask_class2d,
        )

    def extract_raw_data(
        self,
        relion_dataset: RelionParticleDataset,
        indices: NDArrayLike,
        *,
        n_images_in_parallel: int,
    ) -> Class2DData:
        image_config = relion_dataset.parameter_file[0]["image_config"]
        relion_stack = relion_dataset[np.asarray(indices).astype(int)]

        images = jnp.asarray(relion_stack["images"])
        ctfs = _compute_ctf(
            relion_stack["parameters"]["transfer_theory"],
            image_config,
            n_images_in_parallel,
        )

        coordinate_grid = image_config.get_coordinate_grid(physical=False)
        mask_class2d = FourierMask(
            cxim.CircularCosineMask(
                coordinate_grid,
                radius=image_config.shape[0] * self.mask_radius_fraction,
                rolloff_width=self.mask_rolloff_width,
            ).get()
        )
        images_fft = cxim.fftn(images, axes=(-2, -1))

        return Class2DData(
            images_fft=images_fft,
            ctfs=ctfs,
            image_config=image_config,
            mask=mask_class2d,
        )


### Centering ####
@eqx.filter_vmap(in_axes=(0, 0, None))
def _center_image(
    image: Float[Array, "y_dim x_dim"],
    pose: EulerAnglePose,
    image_config: BasicImageConfig,
) -> Float[Array, "y_dim x_dim"]:
    shift = pose.offset_in_angstroms
    shift_op = PhaseShiftFFT(
        offset=shift,
        frequency_grid=image_config.get_frequency_grid(physical=True, full=False),
    )
    return cxim.irfftn(shift_op.adj_mv(cxim.rfftn(image)))


def center_particle_stack(
    image_stack: Float[Array, "n_images y_dim x_dim"],
    poses: EulerAnglePose,
    image_config: BasicImageConfig,
    n_images_in_parallel: int,
) -> Float[Array, "n_images y_dim x_dim"]:
    return filter_bmap(
        lambda x: _center_image(x[0], x[1], image_config),
        xs=(image_stack, poses),
        batch_size=n_images_in_parallel,
    )


def _get_corner_mask_nopad(
    padded_image_config: BasicImageConfig, original_shape: tuple[int, int]
):
    coordinate_grid = padded_image_config.get_coordinate_grid(physical=False)

    corner_mask = cxim.CircularCosineMask(
        coordinate_grid,
        radius=original_shape[0] // 2,
        rolloff_width=1.0,
    ).get()

    pad_mask = cxim.Rectangular2DCosineMask(
        coordinate_grid,
        x_width=original_shape[0],
        y_width=original_shape[1],
        rolloff_width=1.0,
    ).get()
    # make the masks binary
    # corner_mask = jnp.where(corner_mask > 1e-4, 1.0, 0.0)
    # pad_mask = jnp.where(pad_mask > 1e-4, 1.0, 0.0)

    return (1 - corner_mask) * pad_mask


#### Normalization ####
def _normalize_image_stack(image_stack, image_config, original_shape):
    # import matplotlib.pyplot as plt
    corner_mask = _get_corner_mask_nopad(image_config, original_shape)

    # plt.imshow(corner_mask)
    # plt.imshow(image_stack[0])
    means = jnp.mean(
        image_stack,
        axis=(1, 2),
        keepdims=True,
        where=jnp.where(corner_mask == 1.0, True, False)[None, ...],
    )
    stds = jnp.std(
        image_stack,
        axis=(1, 2),
        keepdims=True,
        ddof=1,
        where=jnp.where(corner_mask == 1.0, True, False)[None, ...],
    )
    # print(stds)
    scale = jnp.where(stds > 0, 1.0 / stds, 0.0)
    # print(scale)
    normalized_stack = (image_stack - means) * scale
    return normalized_stack


#### Whitening ####
def _compute_binned_powerspectrum_stack(
    image_stack: Float[Array, "n_images y_dim x_dim"],
    frequency_grid: Float[Array, "y_dim x_dim 2"],
    corner_mask: Float[Array, "y_dim x_dim"],
):
    # n_pixels = math.prod(image_stack.shape[1:])
    n_pixels = jnp.sum(corner_mask > 1e-4)
    fourier_image_stack = cxim.rfftn(
        image_stack * corner_mask[None, ...], axes=(1, 2)
    ) / jnp.sqrt(n_pixels)

    # Compute norms
    radial_frequency_grid = jnp.linalg.norm(frequency_grid, axis=-1)
    # Compute stack of power spectra
    compute_powerspectrum_stack = jax.vmap(
        lambda im, freq: cxim.compute_binned_powerspectrum(
            im, freq, maximum_frequency=math.sqrt(2) / 2
        ),
        in_axes=[0, None],
        out_axes=(0, None),
    )
    binned_powerspectrum_stack, frequency_bins = compute_powerspectrum_stack(
        fourier_image_stack, radial_frequency_grid
    )
    return binned_powerspectrum_stack, frequency_bins


# def _compute_whitening_filter(
#     relion_dataset: RelionParticleDataset,
#     n_images_in_parallel: int,
#     target_box_size: int | None,
#     *,
#     interpolation_mode: str,
#     outputs_squared: bool,
# ):

#     image_config = relion_dataset.parameter_file[0]["image_config"]
#     if target_box_size is not None:
#         image_config = _get_downsampled_image_config(image_config, target_box_size)

#     frequency_grid = image_config.get_frequency_grid(physical=False)
#     coordinate_grid = image_config.get_coordinate_grid(physical=False)
#     radial_frequency_grid = jnp.linalg.norm(frequency_grid, axis=-1)

#     corner_mask = (
#         1
#         - cxim.CircularCosineMask(
#             coordinate_grid,
#             radius=image_config.shape[0] * 0.5,
#             rolloff_width=0.1,
#         ).get()
#     )
#     n_images = len(relion_dataset)

#     # compute for one image to check the shape
#     tmp_image = jnp.asarray(relion_dataset[0]["images"][None, ...])
#     if target_box_size is not None:
#         tmp_image, _ = _downsample_images(
#             tmp_image,
#             image_config,
#             target_box_size=target_box_size,
#             n_images_in_parallel=n_images_in_parallel,
#         )
#     tmp_powerspectrum_stack, frequency_bins = _compute_binned_powerspectrum_stack(
#         tmp_image, frequency_grid, corner_mask
#     )
#     binned_power_spectrum = jnp.zeros((tmp_powerspectrum_stack.shape[1],))
#     for i in tqdm(
#         range(0, n_images, n_images_in_parallel),
#         desc="Computing whitening filter",
#         unit="batch",
#     ):
#         batch_indices = np.arange(i, min(i + n_images_in_parallel, n_images))
#         stack = relion_dataset[batch_indices]
#         images = jnp.asarray(stack["images"])
#         if target_box_size is not None:
#             images, _ = _downsample_images(
#                 images,
#                 image_config,
#                 target_box_size=target_box_size,
#                 n_images_in_parallel=n_images_in_parallel,
#             )

#         tmp_powerspectrum_stack, frequency_bins = _compute_binned_powerspectrum_stack(
#             images, frequency_grid, corner_mask
#         )
#         binned_power_spectrum += jnp.sum(tmp_powerspectrum_stack, axis=0)

#     binned_powerspectrum = binned_power_spectrum / n_images

#     # Put onto a grid
#     binned_powerspectrum_on_grid = cxim.radial_average_to_grid(
#         binned_powerspectrum,
#         frequency_bins,
#         radial_frequency_grid,
#         interpolation_mode=interpolation_mode,
#     )
#     new_shape = image_config.shape
#     # Compute inverse square root (or inverse square)
#     inverse_fn = jax.lax.reciprocal if outputs_squared else jax.lax.rsqrt
#     whitening_filter = jnp.where(
#         jnp.isclose(binned_powerspectrum_on_grid, 0.0),
#         0.0,
#         inverse_fn(binned_powerspectrum_on_grid),
#     )
#     # Set zero mode to 0, defining the filter to zero out these modes
#     whitening_filter = whitening_filter.at[0, 0].set(0.0)
#     # If the image size is even, there can be an issue with the nyquist corner
#     if new_shape[0] % 2 == 0 and new_shape[1] % 2 == 0:
#         whitening_filter =
# whitening_filter.at[new_shape[0] // 2, new_shape[1] // 2].set(
#             0.0
#         )

#     whitening_filter = cxim.fftn(cxim.irfftn(whitening_filter))
#     return whitening_filter


def _compute_whitening_filter(
    relion_dataset: RelionParticleDataset,
    n_images_in_parallel: int,
):
    image_config = relion_dataset.parameter_file[0]["image_config"]
    whitening_mask = _get_corner_mask_nopad(image_config, image_config.shape)

    # import matplotlib.pyplot as plt
    # plt.imshow(whitening_mask)

    n_images = len(relion_dataset)
    n_mask_pixels = jnp.sum(whitening_mask)

    # compute for one image to check the shape
    mean_est = 0.0
    noise_psd_est = jnp.zeros(image_config.shape)
    # batch_pad_to_shape = jax.vmap(cxim.pad_to_shape, in_axes=(0, None))

    for i in tqdm(
        range(0, n_images, n_images_in_parallel),
        desc="Computing whitening filter",
        unit="batch",
    ):
        batch_indices = np.arange(i, min(i + n_images_in_parallel, n_images))
        stack = relion_dataset[batch_indices]
        images = jnp.asarray(stack["images"])
        images = images * whitening_mask[None, ...]
        mean_est += images.sum()
        noise_psd_est += jnp.sum(jnp.abs(cxim.fftn(images, axes=(-2, -1))) ** 2, axis=0)

    mean_est /= n_images * n_mask_pixels
    noise_psd_est /= n_images * n_mask_pixels
    noise_psd_est = noise_psd_est.at[0, 0].add(-(mean_est**2))
    whitening_filter = jnp.where(
        jnp.isclose(noise_psd_est, 0.0),
        0.0,
        jax.lax.rsqrt(noise_psd_est),
    )
    whitening_filter = whitening_filter.at[0, 0].set(0.0)

    return whitening_filter


@eqx.filter_vmap(in_axes=(0, None))
def _downsample_image(
    image: Float[Array, "y_dim x_dim"],
    ds_shape: tuple[int, int],
):
    image_ds = cxim.fourier_crop_to_shape(
        image, shape=ds_shape, preserve_mean=True, outputs_real_space=True
    )
    return image_ds


def _get_downsampled_image_config(
    image_config: BasicImageConfig, target_box_size: int
) -> BasicImageConfig:
    downsample_factor = image_config.shape[0] / target_box_size
    ds_pixel_size = image_config.pixel_size * downsample_factor
    ds_image_config = BasicImageConfig(
        shape=(target_box_size, target_box_size),
        pixel_size=ds_pixel_size,
        voltage_in_kilovolts=image_config.voltage_in_kilovolts,
        precompute_mode="all",
    )
    return ds_image_config


def _downsample_images(
    images: Float[Array, "n_images y_dim x_dim"],
    image_config: BasicImageConfig,
    target_box_size: int,
    whitening_filter: Float[Array, "y_dim x_dim"] | None,
    *,
    n_images_in_parallel: int,
):
    new_shape = (target_box_size, target_box_size)
    ds_image_config = _get_downsampled_image_config(image_config, target_box_size)

    if whitening_filter is not None:
        whitening_filter_ds = cxim.crop_to_shape(
            jnp.fft.fftshift(whitening_filter), shape=new_shape
        )
        whitening_filter_ds = jnp.fft.ifftshift(whitening_filter_ds)
    else:
        whitening_filter_ds = None

    images_ds = filter_bmap(
        lambda x: _downsample_image(x, new_shape),
        xs=images,
        batch_size=n_images_in_parallel,
    )
    return images_ds, ds_image_config, whitening_filter_ds


@eqx.filter_vmap(in_axes=(eqx.if_array(0), None))
def _compute_ctf_batch(
    transfer_theory: ContrastTransferTheory, image_config: BasicImageConfig
) -> Float[Array, "y_dim x_dim"]:
    frequency_grid = image_config.get_frequency_grid(physical=True, full=True)

    return transfer_theory.ctf(
        frequency_grid,
        wavelength_in_angstroms=image_config.wavelength_in_angstroms,
        phase_shift=transfer_theory.phase_shift,
        amplitude_contrast_ratio=transfer_theory.amplitude_contrast_ratio,
        outputs_exp=False,
    )


@eqx.filter_jit
def _compute_ctf(
    transfer_theory: ContrastTransferTheory,
    image_config: BasicImageConfig,
    n_images_in_parallel: int,
) -> Float[Array, "n_images y_dim x_dim"]:
    return filter_bmap(
        lambda x: _compute_ctf_batch(x, image_config),
        xs=transfer_theory,
        batch_size=n_images_in_parallel,
    )
