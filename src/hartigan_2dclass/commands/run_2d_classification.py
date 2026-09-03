#!/usr/bin/env python3
"""
Run 2D classification on a RELION particle stack.

Inputs are read from a YAML config file and validated with pydantic. Any field
can be overridden on the command line: top-level fields have a matching
``--<field>`` flag, and nested option-group fields can be set with a repeatable
``--set section.key=value`` (values are parsed as YAML scalars).

The clustering method is chosen with ``method`` (or ``--method``):

    b-lloyd      batch Lloyd            (Lloyd2DClass)
    on-hartigan  online Hartigan       (Hartigan2DClass)
    b-hartigan   batch Hartigan        (BatchHartigan2DClass)
"""

import argparse
import logging
import pathlib
import re
from typing import Any, Dict, Optional
from typing_extensions import Literal

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import yaml
from cryospax import RelionParticleDataset, RelionParticleParameterFile
from pydantic import (
    BaseModel,
    Field,
    NonNegativeInt,
    PositiveFloat,
    PositiveInt,
)

from hartigan_2dclass import (
    BatchHartigan2DClass,
    Class2DToolbox,
    Hartigan2DClass,
    Lloyd2DClass,
)


# Map the user-facing method name to the fit class that implements it.
METHOD_TO_CLASS = {
    "b-lloyd": Lloyd2DClass,
    "on-hartigan": Hartigan2DClass,
    "b-hartigan": BatchHartigan2DClass,
}
Method = Literal["b-lloyd", "on-hartigan", "b-hartigan"]


# --------------------------------------------------------------------------- #
# Nested option groups (mirror the arguments of Class2DToolbox).
# --------------------------------------------------------------------------- #
class SE3GridSearchOptions(BaseModel, extra="forbid"):
    """Options for the hierarchical SE(3) grid search."""

    shift_search_range_in_A: float = Field(
        20.0, description="Half-width of the shift search range (Angstroms)."
    )
    base_res: PositiveInt = Field(2, description="Base angular resolution level.")
    n_rounds: PositiveInt = Field(5, description="Number of refinement rounds.")
    n_candidates: PositiveInt = Field(
        6, description="Number of candidates carried between rounds."
    )


class ComputeOptions(BaseModel, extra="forbid"):
    """Parallelism / batching knobs for the compute kernels."""

    n_images_in_parallel: PositiveInt = Field(
        200, description="Number of images processed in parallel."
    )
    n_classes_in_parallel: PositiveInt = Field(
        2, description="Number of classes processed in parallel."
    )
    n_angles_in_parallel: PositiveInt = Field(
        6, description="Number of angles processed in parallel."
    )


class PreprocessingOptions(BaseModel, extra="forbid"):
    """Dataset preprocessing / windowing options."""

    centers_particles: bool = Field(
        False, description="If True, center particles during preprocessing."
    )
    padding_factor: PositiveFloat = Field(
        2.0, description="Padding factor applied to the box."
    )
    window_dataset: bool = Field(
        True, description="If True, apply a soft real-space window to the images."
    )
    window_inner_radius: PositiveFloat = Field(
        0.85, description="Inner radius of the windowing mask (box fraction)."
    )
    window_outer_radius: PositiveFloat = Field(
        0.95, description="Outer radius of the windowing mask (box fraction)."
    )


class RotationOptions(BaseModel, extra="forbid"):
    """Interpolation options for image rotation."""

    order: Literal[0, 1] = Field(0, description="Interpolation order (0 or 1).")
    mode: Literal["constant", "nearest", "wrap", "reflect", "mirror"] = Field(
        "wrap", description="Boundary handling mode."
    )
    cval: float = Field(0.0, description="Fill value for 'constant' mode.")


class MaskOptions(BaseModel, extra="forbid"):
    """Circular mask options."""

    radius_fraction: PositiveFloat = Field(
        0.5, description="Mask radius as a fraction of the box size."
    )
    rolloff_width: PositiveFloat = Field(1.0, description="Width of the mask rolloff.")


# --------------------------------------------------------------------------- #
# Top-level config.
# --------------------------------------------------------------------------- #
class Run2DClassificationConfig(BaseModel, extra="forbid"):
    """Parameters for a 2D classification run."""

    # Method
    method: Method = Field(
        description="Clustering method: 'b-lloyd', 'on-hartigan', or 'b-hartigan'."
    )

    # I/O -- dataset
    path_to_starfile: pathlib.Path = Field(
        description="Path to the RELION particle star file."
    )
    path_to_relion_project: pathlib.Path = Field(
        description="Path to the RELION project directory (holds the .mrcs)."
    )
    parameter_file_options: Dict[str, Any] = Field(
        default_factory=lambda: {"broadcasts_image_config": False},
        description="Options forwarded to RelionParticleParameterFile.",
    )

    # I/O -- output
    diagnostic_output_dir: pathlib.Path = Field(
        description="Directory where diagnostic plots and the final solution are written."
    )
    overwrite: bool = Field(
        False,
        description="If False, refuse to run when the output directory exists and is "
        "not empty.",
    )

    # Clustering setup
    n_classes: PositiveInt = Field(50, description="Number of classes.")
    downsample_box_size: Optional[PositiveInt] = Field(
        64, description="Box size to downsample images to (None for no downsampling)."
    )
    max_iters: PositiveInt = Field(20, description="Maximum number of iterations.")
    uses_minibatches: bool = Field(
        True,
        description="If True, run on minibatches of n_classes * batch_size_per_class.",
    )
    batch_size_per_class: Optional[PositiveInt] = Field(
        100,
        description="Minibatch size per class. Required when uses_minibatches is True.",
    )
    chunk_size_per_class: Optional[PositiveInt] = Field(
        1,
        description="'b-hartigan' only. Assign the batch in chunks of n_classes * "
        "chunk_size_per_class images, re-averaging after each chunk. This is a "
        "stability knob: the Hartigan score is a single-point quantity, so a whole "
        "batch assigned against fixed averages collapses into the lightest class. "
        "1 is closest to online Hartigan; None reproduces that unstable single-shot "
        "batch.",
    )
    rng_seed: NonNegativeInt = Field(0, description="Seed for the JAX PRNG key.")

    # Restart
    resume: bool = Field(
        False,
        description="Resume the job in diagnostic_output_dir: load the latest "
        "'*_quantities.npz' checkpoint found there and run only the remaining "
        "iterations, appending to that directory in place. Enable from the command "
        "line with --continue. If no checkpoint is found, the job runs from scratch.",
    )

    # Whitening filter
    whitening_filter_path: Optional[pathlib.Path] = Field(
        default=None,
        description="Path to a .npy whitening filter. Loaded if it exists; the compute "
        "target when compute_whitening_filter is True.",
    )
    compute_whitening_filter: bool = Field(
        False,
        description="If True, compute the whitening filter and save it to "
        "whitening_filter_path (which must be set) before running.",
    )

    # Numerics
    enable_x64: bool = Field(
        False,
        description="If True, enable JAX double precision. Recommended for the online "
        "methods, whose incremental averaging is unstable in float32.",
    )

    # Option groups (forwarded to Class2DToolbox)
    se3_grid_search_options: SE3GridSearchOptions = Field(
        default_factory=SE3GridSearchOptions
    )
    compute_options: ComputeOptions = Field(default_factory=ComputeOptions)
    preprocessing_options: PreprocessingOptions = Field(
        default_factory=PreprocessingOptions
    )
    rotation_options: RotationOptions = Field(default_factory=RotationOptions)
    mask_options: MaskOptions = Field(default_factory=MaskOptions)

    def model_post_init(self, __context) -> None:
        if self.uses_minibatches and self.batch_size_per_class is None:
            raise ValueError(
                "batch_size_per_class must be set when uses_minibatches is True."
            )
        if self.compute_whitening_filter and self.whitening_filter_path is None:
            raise ValueError(
                "whitening_filter_path must be set when compute_whitening_filter is True."
            )


# --------------------------------------------------------------------------- #
# CLI plumbing.
# --------------------------------------------------------------------------- #
def add_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument(
        "--config", type=str, default=None, help="Path to the config (yaml) file."
    )
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Override a config field, e.g. --set se3_grid_search_options.n_rounds=3. "
        "Repeatable. Values are parsed as YAML scalars.",
    )
    parser.add_argument(
        "--continue",
        dest="do_continue",
        action="store_true",
        help="Resume the job in diagnostic_output_dir from its latest checkpoint "
        "(equivalent to resume: true). If absent, the job runs from scratch.",
    )
    # One flag per top-level field so any scalar can be overridden directly.
    for name, field in Run2DClassificationConfig.model_fields.items():
        parser.add_argument(
            f"--{name}",
            dest=name,
            type=str,
            default=None,
            help=field.description,
        )
    return parser


def _set_nested(d: dict, dotted_key: str, value: Any) -> None:
    """Set d[a][b][c] = value for dotted_key 'a.b.c', creating dicts as needed."""
    keys = dotted_key.split(".")
    node = d
    for key in keys[:-1]:
        node = node.setdefault(key, {})
        if not isinstance(node, dict):
            raise ValueError(f"Cannot set '{dotted_key}': '{key}' is not a section.")
    node[keys[-1]] = value


def _apply_overrides(config_dict: dict, args: argparse.Namespace) -> dict:
    # Top-level named flags.
    for name in Run2DClassificationConfig.model_fields:
        raw = getattr(args, name, None)
        if raw is not None:
            config_dict[name] = yaml.safe_load(raw)
    # Nested --set overrides.
    for item in args.overrides:
        if "=" not in item:
            raise ValueError(f"Invalid override '{item}', expected KEY=VALUE.")
        key, raw = item.split("=", 1)
        _set_nested(config_dict, key.strip(), yaml.safe_load(raw))
    # --continue is a convenience flag for resume: true (only forces it on).
    if getattr(args, "do_continue", False):
        config_dict["resume"] = True
    return config_dict


_CHECKPOINT_RE = re.compile(r"it_(\d+)_quantities\.npz$")


def _find_latest_checkpoint(
    output_dir: pathlib.Path,
) -> Optional[tuple[pathlib.Path, int]]:
    """Return (path, iteration_index) of the highest-numbered ``*it_N_quantities.npz``
    checkpoint in ``output_dir``, or None if there is none."""
    if not output_dir.exists():
        return None
    best: Optional[tuple[pathlib.Path, int]] = None
    for path in output_dir.glob("*it_*_quantities.npz"):
        match = _CHECKPOINT_RE.search(path.name)
        if match is None:
            continue
        index = int(match.group(1))
        if best is None or index > best[1]:
            best = (path, index)
    return best


# --------------------------------------------------------------------------- #
# Main.
# --------------------------------------------------------------------------- #
def main(args: argparse.Namespace) -> None:
    config_dict: dict = {}
    if args.config is not None:
        with open(args.config, "r") as f:
            config_dict = yaml.safe_load(f) or {}
    config_dict = _apply_overrides(config_dict, args)
    config = Run2DClassificationConfig(**config_dict)

    if config.enable_x64:
        jax.config.update("jax_enable_x64", True)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    output_dir = config.diagnostic_output_dir

    # Resume: locate the latest checkpoint in the output directory and continue
    # from it, running only the remaining iterations in place.
    continue_from: Optional[pathlib.Path] = None
    start_iter = 0
    if config.resume:
        checkpoint = _find_latest_checkpoint(output_dir)
        if checkpoint is None:
            logging.warning(
                "--continue requested but no '*_quantities.npz' checkpoint was found "
                "in %s; running from scratch.",
                output_dir,
            )
        else:
            continue_from, last_iter = checkpoint
            start_iter = last_iter + 1
            logging.info(
                "Continuing job in %s from %s (last completed iteration %d); "
                "running iterations %d..%d.",
                output_dir,
                continue_from.name,
                last_iter,
                start_iter,
                config.max_iters - 1,
            )
            if start_iter >= config.max_iters:
                logging.warning(
                    "Checkpoint is already at iteration %d and max_iters=%d, so no "
                    "further iterations will run; only the final class averages are "
                    "recomputed. Increase max_iters to iterate more.",
                    last_iter,
                    config.max_iters,
                )

    # On a fresh run (not resuming) guard against clobbering a non-empty directory.
    if start_iter == 0:
        if output_dir.exists() and any(output_dir.iterdir()) and not config.overwrite:
            raise FileExistsError(
                f"Output directory {output_dir} already exists and is not empty. "
                "Set overwrite=True to overwrite, or pass --continue to resume it."
            )

    # Dataset.
    logging.info("Loading dataset from %s", config.path_to_starfile)
    parameter_file = RelionParticleParameterFile(
        config.path_to_starfile, options=config.parameter_file_options
    )
    relion_dataset = RelionParticleDataset(
        parameter_file,
        path_to_relion_project=config.path_to_relion_project,
    )

    # Toolbox.
    toolbox = Class2DToolbox(
        n_classes=config.n_classes,
        se3_grid_search_options=config.se3_grid_search_options.model_dump(),
        compute_options=config.compute_options.model_dump(),
        preprocessing_options=config.preprocessing_options.model_dump(),
        rotation_options=config.rotation_options.model_dump(),
        mask_options=config.mask_options.model_dump(),
    )

    # Whitening filter: load if present, else optionally compute + save, else None.
    whitening_filter = None
    wf_path = config.whitening_filter_path
    if config.compute_whitening_filter:
        assert wf_path is not None  # enforced by model_post_init
        logging.info("Computing whitening filter...")
        whitening_filter = jnp.asarray(toolbox.compute_whitening_filter(relion_dataset))
        np.save(wf_path, np.asarray(whitening_filter))
        logging.info("Whitening filter saved to %s", wf_path)
    elif wf_path is not None:
        if not wf_path.exists():
            raise FileNotFoundError(
                f"whitening_filter_path {wf_path} does not exist. Set "
                "compute_whitening_filter=True to compute it."
            )
        logging.info("Loading whitening filter from %s", wf_path)
        whitening_filter = jnp.asarray(np.load(wf_path))

    # Build and run the classifier.
    # `chunk_size_per_class` only exists on the batch-Hartigan solver.
    method_kwargs = (
        dict(chunk_size_per_class=config.chunk_size_per_class)
        if config.method == "b-hartigan"
        else {}
    )
    class2d = METHOD_TO_CLASS[config.method](
        max_iters=config.max_iters,
        toolbox=toolbox,
        uses_minibatches=config.uses_minibatches,
        batch_size_per_class=config.batch_size_per_class,
        **method_kwargs,
    )

    logging.info("Running 2D classification with method '%s'...", config.method)
    class2d.fit(
        jr.key(config.rng_seed),
        relion_dataset=relion_dataset,
        downsample_box_size=config.downsample_box_size,
        whitening_filter=whitening_filter,
        diagnostic_output_dir=str(output_dir),
        continue_from=str(continue_from) if continue_from is not None else None,
        start_iter=start_iter,
    )

    # Write the resolved config after the run: a fresh fit() wipes the output
    # directory on entry, so writing it earlier would lose it.
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "config.yaml", "w") as f:
        yaml.safe_dump(config.model_dump(mode="json"), f, sort_keys=False)
    logging.info("2D classification complete. Output written to %s", output_dir)


def main_cli() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=yaml.dump(Run2DClassificationConfig.model_json_schema(), indent=4),
    )
    main(add_args(parser).parse_args())


if __name__ == "__main__":
    main_cli()
