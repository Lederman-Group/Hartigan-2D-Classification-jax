#!/usr/bin/env python3
"""
Run 2D classification on a RELION particle dataset using both Lloyd and
Hartigan k-means algorithms on the same data. Saves class averages, per-image
assignments, final in-plane angles, and a log file with comparison metrics.

Output layout::

    output_dir/
    ├── lloyd/
    │   ├── class_averages.npy    # (n_classes, H, W), real-space
    │   ├── assignments.npy       # (n_images,), int — cluster index per image
    │   ├── angles.npy            # (n_images, n_classes), float —
                                    best angle per image per class
    │   ├── populations.npy       # (n_classes,), int — particles per class
    │   └── recon_errors.npy      # (n_images,), float — per-image reconstruction error
    ├── hartigan/
    │   ├── class_averages.npy
    │   ├── assignments.npy
    │   ├── angles.npy
    │   ├── populations.npy
    │   └── recon_errors.npy
    ├── <config_basename>.yaml    # copy of the input config
    └── YYYY-MM-DD-HH.log        # run log with all metrics
"""

import argparse
import datetime
import logging
import shutil
import sys
from pathlib import Path
from typing import Optional
from typing_extensions import Literal

import cryojax.ndimage as cxim
import equinox as eqx
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import yaml
from cryospax import RelionParticleDataset, RelionParticleParameterFile
from pydantic import BaseModel, Field, PositiveInt

from hartigan_2dclass.class2d import Hartigan2DClass, Lloyd2DClass
from hartigan_2dclass.grid_search import FourierSpaceHierarchicalAngleSearch
from hartigan_2dclass.metrics import (
    adjusted_rand_index,
    compute_recon_errors,
    mean_pairwise_ncc,
    n_sparse_classes,
    normalized_mutual_info,
    population_entropy,
)

from ..operators import FourierMask


# ---------------------------------------------------------------------------
# Configuration schema
# ---------------------------------------------------------------------------


class Class2DConfig(BaseModel, extra="forbid"):
    """Parameters for running 2D classification with Lloyd and Hartigan."""

    # --- Data ---
    path_to_dataset: Path = Field(
        description="Path to the RELION project directory that contains the star file."
    )
    starfile_name: str = Field(
        "particles.star",
        description="Name of the RELION star file inside path_to_dataset.",
    )

    # --- Classification ---
    n_classes: PositiveInt = Field(10, description="Number of 2D classes.")
    max_iters: PositiveInt = Field(100, description="Maximum number of iterations.")
    batch_size_per_class: PositiveInt = Field(
        100, description="Particles per class used to build the working subset."
    )
    n_images_in_parallel: PositiveInt = Field(
        100, description="Number of images processed in parallel by JAX."
    )
    init_method: Literal["random partition", "random centers", "kmeans++"] = Field(
        "random partition", description="Initialization strategy for k-means."
    )
    rng_seed: int = Field(42, description="Random seed for reproducibility.")

    # --- Mask ---
    mask_radius: Optional[PositiveInt] = Field(
        None,
        description=(
            "Radius of the circular cosine mask in pixels. " "Defaults to box_size // 2."
        ),
    )
    mask_rolloff_width: float = Field(
        1.0, description="Rolloff width (in pixels) for the cosine mask taper."
    )

    # --- Output ---
    output_dir: Path = Field(description="Directory to write all outputs into.")
    overwrite: bool = Field(
        False, description="Allow overwriting an existing output_dir."
    )


# ---------------------------------------------------------------------------
# CTF computation (mirrors the notebook helper)
# ---------------------------------------------------------------------------


@eqx.filter_vmap(in_axes=(eqx.if_array(0), None))
def _compute_ctf(transfer_theory, image_config):
    frequency_grid = image_config.get_frequency_grid(physical=True, full=True)
    return transfer_theory.ctf(
        frequency_grid,
        wavelength_in_angstroms=image_config.wavelength_in_angstroms,
        phase_shift=transfer_theory.phase_shift,
        amplitude_contrast_ratio=transfer_theory.amplitude_contrast_ratio,
        outputs_exp=False,
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _mkbasedir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def _setup_logger(log_path: Path) -> logging.Logger:
    logger = logging.getLogger("run_2d_classification")
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
    fh = logging.FileHandler(log_path, mode="a")
    fh.setFormatter(fmt)
    logger.addHandler(fh)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)
    return logger


# ---------------------------------------------------------------------------
# Main logic
# ---------------------------------------------------------------------------


def add_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to a YAML config file (see --help epilog for schema).",
    )
    return parser


def main(args) -> None:
    # --- Load and validate config ---
    with open(args.config, "r") as f:
        config = Class2DConfig(**yaml.safe_load(f))

    output_dir = config.output_dir
    if output_dir.exists() and not config.overwrite:
        raise FileExistsError(
            f"Output directory '{output_dir}' already exists. "
            "Set overwrite: true in the config to allow overwriting."
        )

    lloyd_dir = output_dir / "lloyd"
    hartigan_dir = output_dir / "hartigan"
    for d in (output_dir, lloyd_dir, hartigan_dir):
        _mkbasedir(d)

    # --- Logging ---
    log_name = datetime.datetime.now().strftime("%Y-%m-%d-%H") + ".log"
    logger = _setup_logger(output_dir / log_name)

    shutil.copy(args.config, output_dir / Path(args.config).name)
    logger.info("Config copied to %s", output_dir / Path(args.config).name)

    # --- Load dataset ---
    star_path = config.path_to_dataset / config.starfile_name
    logger.info("Loading dataset from %s", star_path)

    parameter_file = RelionParticleParameterFile(
        str(star_path),
        options={"broadcasts_image_config": False},
    )
    relion_dataset = RelionParticleDataset(
        parameter_file,
        path_to_relion_project=str(config.path_to_dataset),
    )
    image_config = parameter_file[0]["image_config"]

    coordinate_grid = image_config.get_coordinate_grid(physical=False)
    frequency_grid = image_config.get_frequency_grid(physical=False, full=True)

    mask_radius = config.mask_radius or (coordinate_grid.shape[0] // 2)
    mask_operator = FourierMask(
        cxim.CircularCosineMask(
            coordinate_grid,
            radius=mask_radius,
            rolloff_width=config.mask_rolloff_width,
        ).get()
    )
    logger.info(
        "Mask: circular cosine, radius=%d px, rolloff=%.1f",
        mask_radius,
        config.mask_rolloff_width,
    )

    logger.info("Loading images and computing CTFs ...")
    relion_stack = relion_dataset[:]
    images = jnp.asarray(relion_stack["images"])
    transfer_theory = relion_stack["parameters"]["transfer_theory"]
    ctfs = _compute_ctf(transfer_theory, image_config)
    logger.info(
        "Loaded %d images, box size %dx%d",
        images.shape[0],
        images.shape[1],
        images.shape[2],
    )

    # Pre-compute Fourier-space images once; reused for reconstruction errors
    images_fft = cxim.fftn(images, axes=(-2, -1))

    # --- Build classifiers ---
    key = jr.key(config.rng_seed)

    angle_grid_search = FourierSpaceHierarchicalAngleSearch(
        frequency_grid=frequency_grid,
        mask_operator=mask_operator,
    )

    fit_kwargs = dict(
        images=images,
        ctfs=ctfs,
        mask_operator=mask_operator,
        image_config=image_config,
        init_method=config.init_method,
        n_images_in_parallel=config.n_images_in_parallel,
    )

    common_kwargs = dict(
        max_iters=config.max_iters,
        batch_size_per_class=config.batch_size_per_class,
        n_classes=config.n_classes,
        angle_grid_search=angle_grid_search,
    )

    # --- Lloyd ---
    logger.info(
        "Running Lloyd 2D classification " "(n_classes=%d, max_iters=%d, init=%s) ...",
        config.n_classes,
        config.max_iters,
        config.init_method,
    )
    centroids_lloyd, assignments_lloyd, n_iters_lloyd, angles_lloyd = Lloyd2DClass(
        **common_kwargs
    ).fit(key=key, **fit_kwargs)
    logger.info("Lloyd converged in %d iterations.", n_iters_lloyd)

    # --- Hartigan ---
    logger.info(
        "Running Hartigan 2D classification " "(n_classes=%d, max_iters=%d, init=%s) ...",
        config.n_classes,
        config.max_iters,
        config.init_method,
    )
    centroids_hartigan, assignments_hartigan, n_iters_hartigan, angles_hartigan = (
        Hartigan2DClass(**common_kwargs).fit(key=key, **fit_kwargs)
    )
    logger.info("Hartigan converged in %d iterations.", n_iters_hartigan)

    # --- Convert to numpy ---
    assignments_lloyd_np = np.array(assignments_lloyd)
    assignments_hartigan_np = np.array(assignments_hartigan)
    centroids_lloyd_np = np.array(centroids_lloyd)
    centroids_hartigan_np = np.array(centroids_hartigan)
    angles_lloyd_np = np.array(angles_lloyd)
    angles_hartigan_np = np.array(angles_hartigan)

    # --- Populations ---
    populations_lloyd = np.array(
        jnp.bincount(assignments_lloyd, minlength=config.n_classes)
    )
    populations_hartigan = np.array(
        jnp.bincount(assignments_hartigan, minlength=config.n_classes)
    )
    logger.info("Lloyd    populations: %s", populations_lloyd.tolist())
    logger.info("Hartigan populations: %s", populations_hartigan.tolist())

    # --- Metrics ---
    logger.info("--- Metrics ---")

    # NMI and ARI (agreement between the two methods)
    nmi = normalized_mutual_info(assignments_lloyd_np, assignments_hartigan_np)
    ari = adjusted_rand_index(assignments_lloyd_np, assignments_hartigan_np)
    logger.info("NMI (Lloyd vs Hartigan): %.6f", nmi)
    logger.info("ARI (Lloyd vs Hartigan): %.6f", ari)

    # Population entropy (per method)
    entropy_lloyd = population_entropy(populations_lloyd)
    entropy_hartigan = population_entropy(populations_hartigan)
    logger.info("Population entropy — Lloyd:    %.6f nats", entropy_lloyd)
    logger.info("Population entropy — Hartigan: %.6f nats", entropy_hartigan)

    # Empty / near-empty classes (< 1% of total particles)
    n_empty_lloyd = n_sparse_classes(populations_lloyd)
    n_empty_hartigan = n_sparse_classes(populations_hartigan)
    logger.info(
        "Classes with < 1%% of particles — Lloyd: %d, Hartigan: %d",
        n_empty_lloyd,
        n_empty_hartigan,
    )

    # Mean pairwise NCC between class averages (per method)
    ncc_lloyd = mean_pairwise_ncc(centroids_lloyd_np)
    ncc_hartigan = mean_pairwise_ncc(centroids_hartigan_np)
    logger.info("Mean pairwise class NCC — Lloyd:    %.6f", ncc_lloyd)
    logger.info("Mean pairwise class NCC — Hartigan: %.6f", ncc_hartigan)

    # Intra-class reconstruction error (per image, then summarised)
    logger.info("Computing reconstruction errors ...")
    centroids_lloyd_fft = cxim.fftn(jnp.array(centroids_lloyd_np), axes=(-2, -1))
    centroids_hartigan_fft = cxim.fftn(jnp.array(centroids_hartigan_np), axes=(-2, -1))

    recon_errors_lloyd = np.array(
        compute_recon_errors(
            images_fft,
            ctfs,
            centroids_lloyd_fft,
            assignments_lloyd,
            angles_lloyd,
            mask_operator,
            frequency_grid,
            config.n_images_in_parallel,
        )
    )
    recon_errors_hartigan = np.array(
        compute_recon_errors(
            images_fft,
            ctfs,
            centroids_hartigan_fft,
            assignments_hartigan,
            angles_hartigan,
            mask_operator,
            frequency_grid,
            config.n_images_in_parallel,
        )
    )
    logger.info("Mean reconstruction error — Lloyd:    %.6e", recon_errors_lloyd.mean())
    logger.info(
        "Mean reconstruction error — Hartigan: %.6e", recon_errors_hartigan.mean()
    )

    # --- Save outputs ---
    np.save(lloyd_dir / "class_averages.npy", centroids_lloyd_np)
    np.save(lloyd_dir / "assignments.npy", assignments_lloyd_np)
    np.save(lloyd_dir / "angles.npy", angles_lloyd_np)
    np.save(lloyd_dir / "populations.npy", populations_lloyd)
    np.save(lloyd_dir / "recon_errors.npy", recon_errors_lloyd)
    logger.info("Lloyd results written to %s", lloyd_dir)

    np.save(hartigan_dir / "class_averages.npy", centroids_hartigan_np)
    np.save(hartigan_dir / "assignments.npy", assignments_hartigan_np)
    np.save(hartigan_dir / "angles.npy", angles_hartigan_np)
    np.save(hartigan_dir / "populations.npy", populations_hartigan)
    np.save(hartigan_dir / "recon_errors.npy", recon_errors_hartigan)
    logger.info("Hartigan results written to %s", hartigan_dir)

    logger.info("Done.")


def main_cli() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=yaml.dump(Class2DConfig.model_json_schema(), indent=4),
    )
    main(add_args(parser).parse_args())


if __name__ == "__main__":
    main_cli()
