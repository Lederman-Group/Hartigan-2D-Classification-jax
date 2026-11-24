import logging
import os
import pathlib
from typing import List, Literal, Tuple

import cryojax.simulator as cxs
import equinox as eqx
import jax
import jax.numpy as jnp
from cryojax.io import read_array_from_mrc
from cryojax.ndimage import CircularCosineMask, FourierGaussian
from cryojax.rotations import SO3
from cryospax import (
    RelionParticleDataset,
    RelionParticleParameterFile,
    simulate_particle_stack,
)
from jaxtyping import Array, Float, PRNGKeyArray


def make_relion_parameter_file(
    key: PRNGKeyArray, config: dict
) -> RelionParticleParameterFile:
    """

    This functions writes to disk a starfile containing the
    generated particle parameters. The starfile is saved to the path
    specified in the configuration. The function also returns a
    `cryojax.dataset.RelionParticleParameterFile` object that can be used to read the
    starfile and access the particle parameters.

    **Arguments:**
        key: JAX random key for generating random numbers.
        config: Configuration object containing the parameters for generating the dataset.
    **Returns:**
        parameter_file: A RelionParticleParameterFile object containing
        the generated particle parameters.
    """
    logging.info("Generating Starfile...")
    param_keys = jax.random.split(key, config["number_of_images"])
    particle_parameters = _make_particle_parameters(jnp.array(param_keys), config)

    logging.info("Starfile generated. Saved to {}".format(config["path_to_starfile"]))

    parameter_file = RelionParticleParameterFile(
        path_to_starfile=config["path_to_starfile"],
        mode="w",
        exist_ok=config["overwrite"],
    )
    parameter_file.append(particle_parameters)

    return parameter_file


def simulate_relion_dataset(config: dict) -> RelionParticleDataset:
    os.makedirs(config["path_to_relion_project"], exist_ok=True)

    seed = config["rng_seed"]
    key = jax.random.key(seed)

    key_param, key_stack = jax.random.split(key)
    parameter_file = make_relion_parameter_file(key_param, config)

    if pathlib.Path(config["path_to_volume_parametrization"]).suffix in [
        ".pdb",
        ".cif",
    ]:
        volume = cxs.load_tabulated_volume(
            config["path_to_volume_parametrization"],
            output_type=cxs.GaussianMixtureVolume,
            tabulation="peng",
            include_b_factors=True,
            selection_string="not element H",
        )
    else:
        real_voxel_grid, voxel_size = read_array_from_mrc(
            config["path_to_volume_parametrization"], loads_grid_spacing=True
        )
        assert voxel_size == config["pixel_size"], (
            "The voxel size of the volume must be equal to the"
            " pixel size specified in the config."
            f" {voxel_size} != {config['pixel_size']}"
        )
        volume = cxs.FourierVoxelGridVolume.from_real_voxel_grid(real_voxel_grid)

    mask = CircularCosineMask(
        coordinate_grid=parameter_file[0]["image_config"].get_coordinate_grid(
            physical=False
        ),
        radius=config["mask_radius"],
        rolloff_width=config["mask_rolloff_width"],
    )

    return _simulate_relion_dataset(
        key=key_stack,
        parameter_file=parameter_file,
        path_to_relion_project=config["path_to_relion_project"],
        images_per_file=config["images_per_file"],
        volume=volume,
        mask=mask,
        noise_snr_range=config["noise_snr"],
        data_sign=config["data_sign"],
        applies_noise=config["applies_noise"],
        applies_ctf=config["applies_ctf"],
        overwrite=config["overwrite"],
        batch_size=config["batch_size_for_generation"],
    )


def _simulate_relion_dataset(
    key: PRNGKeyArray,
    parameter_file: RelionParticleParameterFile,
    path_to_relion_project: str,
    images_per_file: int,
    volume: cxs.GaussianMixtureVolume | cxs.FourierVoxelGridVolume,
    mask: CircularCosineMask,
    noise_snr_range: List[float],
    data_sign: Literal["dark-on-light", "light-on-dark"],
    applies_noise: bool = True,
    applies_ctf: bool = True,
    *,
    overwrite: bool = False,
    batch_size: int = 1,
) -> RelionParticleDataset:
    # generate random keys
    key_snr, key_noise = jax.random.split(key, 2)

    # Generate parameters for each image
    snr_per_image = jax.random.uniform(
        key_snr,
        (len(parameter_file),),
        minval=noise_snr_range[0],
        maxval=noise_snr_range[1],
    )

    keys_per_image = jax.random.split(key_noise, len(parameter_file))

    # Bundle arguments and write images
    data_sign_factor = -1.0 if data_sign == "dark-on-light" else 1.0
    constant_args = (volume, mask, data_sign_factor, applies_noise, applies_ctf)
    per_particle_args = (
        keys_per_image,
        snr_per_image,
    )

    relion_dataset = RelionParticleDataset(
        parameter_file=parameter_file,
        path_to_relion_project=path_to_relion_project,
        mode="w",
        mrcfile_options={"overwrite": overwrite},
    )

    simulate_particle_stack(
        dataset=relion_dataset,
        simulate_fn=simulate_image_with_white_gaussian_noise,
        constant_args=constant_args,
        per_particle_args=per_particle_args,
        images_per_file=images_per_file,
        batch_size=batch_size,
        overwrite=overwrite,
    )
    logging.info("Images generated. Saved to {}".format(path_to_relion_project))
    logging.info("Simulated dataset generation complete.")
    return relion_dataset


@eqx.filter_vmap(in_axes=(0, None))
def _make_particle_parameters(key: PRNGKeyArray, config: dict):
    """
    WARNING: this function assumes the `config` has been validated
    by `cryojax_ensemble_refinement.internal.GeneratorConfig`.
    Skipping this step could lead to unexpected behavior.
    """
    image_config = cxs.BasicImageConfig(
        shape=(config["box_size"], config["box_size"]),
        pixel_size=config["pixel_size"],
        voltage_in_kilovolts=config["voltage_in_kilovolts"],
    )
    # Generate random parameters

    # Pose
    # ... instantiate rotations
    key, subkey = jax.random.split(key)  # split the key to use for the next random number

    if config["rotation_distribution"] == "uniform":
        rotation = SO3.sample_uniform(subkey)
    elif config["rotation_distribution"] == "non-uniform":
        rotation = _sample_non_uniform_mixture_rotation(
            mu=jnp.asarray(config["vmf_mu"], dtype=float),
            kappa=config["vmf_kappa"],
            alpha=config["vmf_alpha"],
            key=subkey,
        )
    else:
        raise ValueError(
            f"Unknown rotation distribution {config['rotation_distribution']!r}."
        )
    key, subkey = jax.random.split(key)  # do this everytime you use a key!!

    # ... now in-plane translation
    offset_x_in_angstroms = (
        jax.random.uniform(
            subkey,
            (1,),
            minval=config["offset_x_box_fraction"][0],
            maxval=config["offset_x_box_fraction"][1],
        )
        * image_config.shape[0]
        / 2.0
        * image_config.pixel_size
    )
    key, subkey = jax.random.split(key)

    offset_y_in_angstroms = (
        jax.random.uniform(
            subkey,
            (1,),
            minval=config["offset_y_box_fraction"][0],
            maxval=config["offset_y_box_fraction"][1],
        )
        * image_config.shape[1]
        / 2.0
        * image_config.pixel_size
    )
    key, subkey = jax.random.split(key)

    in_plane_offset_in_angstroms = jnp.concatenate(
        [offset_x_in_angstroms, offset_y_in_angstroms]
    )
    # ... convert 2D in-plane translation to 3D, setting the out-of-plane translation to
    # zero
    offset_in_angstroms = jnp.pad(in_plane_offset_in_angstroms, ((0, 1),))
    # ... build the pose
    pose = cxs.EulerAnglePose.from_rotation_and_translation(rotation, offset_in_angstroms)

    pose = jax.lax.cond(
        config["removes_in_plane_rotation"],
        lambda p: eqx.tree_at(lambda x: x.psi_angle, p, replace_fn=lambda x: x * 0.0),
        lambda p: p,
        pose,
    )

    # CTF Parameters
    # ... defocus
    defocus_in_angstroms = jax.random.uniform(
        subkey,
        (),
        minval=config["defocus_in_angstroms"][0],
        maxval=config["defocus_in_angstroms"][1],
    )
    key, subkey = jax.random.split(key)

    astigmatism_in_angstroms = jax.random.uniform(
        subkey,
        (),
        minval=config["astigmatism_in_angstroms"][0],
        maxval=config["astigmatism_in_angstroms"][1],
    )
    key, subkey = jax.random.split(key)

    astigmatism_angle = jax.random.uniform(
        subkey,
        (),
        minval=config["astigmatism_angle_in_degrees"][0],
        maxval=config["astigmatism_angle_in_degrees"][1],
    )
    key, subkey = jax.random.split(key)

    phase_shift = jax.random.uniform(
        subkey, (), minval=config["phase_shift"][0], maxval=config["phase_shift"][1]
    )
    key, subkey = jax.random.split(key)

    b_factor = jax.random.uniform(
        subkey,
        (),
        minval=config["envelope_b_factor"][0],
        maxval=config["envelope_b_factor"][1],
    )
    # no more random numbers needed

    # now generate your non-random values
    spherical_aberration_in_mm = config["spherical_aberration_in_mm"]
    amplitude_contrast_ratio = config["amplitude_contrast_ratio"]
    ctf_scale_factor = config["ctf_scale_factor"]

    b_factor = jnp.clip(b_factor, 1e-16, None)
    envelope = FourierGaussian(b_factor=b_factor, amplitude=ctf_scale_factor)

    # ... build the CTF
    transfer_theory = cxs.ContrastTransferTheory(
        ctf=cxs.AstigmaticCTF(
            defocus_in_angstroms=defocus_in_angstroms,
            astigmatism_in_angstroms=astigmatism_in_angstroms,
            astigmatism_angle=astigmatism_angle,
            spherical_aberration_in_mm=spherical_aberration_in_mm,
        ),
        amplitude_contrast_ratio=amplitude_contrast_ratio,
        phase_shift=phase_shift,
        envelope=envelope,
    )

    relion_particle_parameters = dict(
        image_config=image_config,
        pose=pose,
        transfer_theory=transfer_theory,
    )
    return relion_particle_parameters


# Non-uniform pose sampling, from cryojax-ensemble-optimization
# (src/cryojax_eo/dataset/_relion_data_simulation.py @ fa7b87d).
def _sample_vmf_rotation(mu: Float[Array, "3"], kappa: float, key: PRNGKeyArray) -> SO3:
    """
    Samples non-uniform rotations.
    Out-of-plane is sampled from a von Mises-Fisher distribution
    In-plane is sampled from a uniform distribution.
    """
    key_dir, key_in_plane = jax.random.split(key)

    # Approximate concentrated directional sampling around `mu`.
    mu_unit = mu / jnp.linalg.norm(mu)
    x = mu_unit + jax.random.normal(key_dir, (3,)) / jnp.sqrt(kappa)
    out_of_plane_direction = x / jnp.linalg.norm(x)

    z_axis = jnp.array([0.0, 0.0, 1.0])
    c = jnp.dot(z_axis, out_of_plane_direction)

    def _align_z_to_direction() -> Float[Array, "3 3"]:
        axis = jnp.cross(z_axis, out_of_plane_direction)
        sin_theta = jnp.linalg.norm(axis)
        axis_unit = axis / jnp.maximum(sin_theta, 1e-12)
        kx, ky, kz = axis_unit
        K = jnp.array([[0.0, -kz, ky], [kz, 0.0, -kx], [-ky, kx, 0.0]])
        return jnp.eye(3) + sin_theta * K + (1.0 - c) * (K @ K)

    # Handle numerically unstable cases (where \abs{v^T z} is close to 1)
    R_align = jax.lax.cond(
        c > 1.0 - 1e-7,
        lambda _: jnp.eye(3),
        lambda _: jax.lax.cond(
            c < -1.0 + 1e-7,
            lambda __: SO3.from_x_radians(jnp.pi).as_matrix(),
            lambda __: _align_z_to_direction(),
            operand=None,
        ),
        operand=None,
    )

    # Uniform in-plane angle around the chosen viewing direction.
    in_plane_angle = jax.random.uniform(
        key_in_plane, shape=(), minval=0.0, maxval=2.0 * jnp.pi
    )
    R_in_plane = SO3.exp(in_plane_angle * out_of_plane_direction).as_matrix()

    return SO3.from_matrix((R_in_plane @ R_align).T)


def _sample_non_uniform_mixture_rotation(
    mu: Float[Array, "3"], kappa: float, alpha: float, key: PRNGKeyArray
) -> SO3:
    """
    Samples rotations from a mixture of non-uniform (vMF) and uniform rotations.
    """
    key_bernoulli, key_uniform, key_vmf = jax.random.split(key, 3)
    use_vmf = jax.random.bernoulli(key_bernoulli, p=alpha)
    uniform = SO3.sample_uniform(key_uniform)
    vmf = _sample_vmf_rotation(mu, kappa, key_vmf)
    return jax.lax.cond(use_vmf, lambda _: vmf, lambda _: uniform, operand=None)


def simulate_image_with_white_gaussian_noise(
    particle_parameters,
    constant_args: Tuple[
        cxs.AbstractVolumeRepresentation, CircularCosineMask, float, bool, bool
    ],
    per_particle_args: Tuple[PRNGKeyArray, float],
) -> Float[
    Array,
    "y_dim x_dim",  # noqa
]:
    """
    Simulates an image given the particle parameters, volume,
    and noise variance. The noise is White Gaussian noise.

    **Arguments:**
        - `particle_parameters`: The particle parameters.
        - `constant_args`: A tuple containing: a tuple of volume parametrizations,
           a mask defining the signal region, and the data_sign.
           A data_sign of 1.0 means dark-on-light, -1.0 means light-on-dark.

        - `per_particle_args`: A containing a random jax key,
            the potential_idx to use, and the signal-to-noise ratio
    **Returns:**
        The simulated image.

    """
    key_noise, snr = per_particle_args
    volume, mask, data_sign, applies_noise, applies_ctf = constant_args

    if applies_ctf:
        transfer_theory = particle_parameters["transfer_theory"]
    else:
        transfer_theory = None
    image_model = cxs.make_image_model(
        volume,
        particle_parameters["image_config"],
        particle_parameters["pose"],
        transfer_theory=transfer_theory,
        signal_region=(mask.get() == 1),
        normalizes_signal=True,
    )

    distribution = cxs.GaussianWhiteNoiseModel(
        image_model,
        variance=1.0,
        signal_scale_factor=jnp.sqrt(snr),
    )
    if applies_noise:
        simulated_image = distribution.sample(key_noise)
    else:
        simulated_image = distribution.compute_signal()
    return data_sign * simulated_image
