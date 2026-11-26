<h1 align='center'>Hartigan k-means for cryo-EM 2D classification in JAX</h1>


## Summary



This repository is our earlier JAX implementation. The paper results were obtained with
[hr2d](https://github.com/Lederman-Group/HR2D-Hartigan-2DClassification/), a PyTorch program that combines the Hartigan
model from this repository with tools and strategies adapted from RELION.

As with HR2D, `hartigan_2dclass` reads a RELION STAR file and its particle stacks. It also includes a simulator
that writes synthetic datasets in the same RELION format.

This repository contains a more "pure" version of the implementation of Hartigan 2D Classification, using nearest neighbor interpolation for rotations by default, and no frequency marching. Although running the algorithm fully online is possible, it might take several hours per iteration for large datasets. For a more functional implementation please use [hr2d](https://github.com/Lederman-Group/HR2D-Hartigan-2DClassification/).

## Installation

`hartigan_2dclass` requires Python 3.11 or later and is tested on Python 3.11, 3.12 and 3.13. A GPU
is recommended for real datasets.

We recommend installing in a fresh Python environment, with JAX installed first for your hardware.
For example, with conda:

```bash
conda create -n hartigan2d python==3.11
conda activate hartigan2d
pip install -U "jax[cuda12]"   # GPU; use `pip install -U jax` for CPU only
pip install "hartigan_2dclass @ git+https://github.com/Lederman-Group/Hartigan-2D-Classification-jax.git"
```

See the [JAX installation guide](https://docs.jax.dev/en/latest/installation.html) for other CUDA
versions and platforms.

## Quick start

```bash
run_2d_classification --config config.yaml
run_2d_classification --config config.yaml --method b-lloyd --n_classes 20
run_2d_classification --config config.yaml --set se3_grid_search_options.n_rounds=3
run_2d_classification --config config.yaml --continue   # resume from the latest checkpoint
```

Every top-level field of the config has a matching `--<field>` flag. Nested fields are set with the
repeatable `--set section.key=value`. `run_2d_classification --help` lists every option with its
description.

A minimal `config.yaml`:

```yaml
method: on-hartigan                       # on-hartigan, b-hartigan or b-lloyd
path_to_starfile: /path/to/particles.star
path_to_relion_project: /path/to/relion/project   # image paths in the STAR file are relative to it
diagnostic_output_dir: ./run_hartigan
n_classes: 50
max_iters: 20
enable_x64: true                          # recommended for on-hartigan and b-hartigan
```

## Methods

| `method`      | Algorithm                                                                  |
|---------------|----------------------------------------------------------------------------|
| `on-hartigan` | Online Hartigan: images are reassigned one at a time and the class averages are updated after each move. |
| `b-hartigan`  | Batch Hartigan: images are assigned in chunks of `n_classes * chunk_size_per_class`, with the averages recomputed after each chunk. |
| `b-lloyd`     | Batch Lloyd: all images are assigned to their nearest class, then the averages are recomputed. |

With `uses_minibatches: true` (the default), each iteration runs on a minibatch of
`n_classes * batch_size_per_class` images.

## Outputs

`diagnostic_output_dir` contains:

- `config.yaml`: the resolved config of the run.
- `*it_N_quantities.npz`: a checkpoint after iteration `N` with the class averages, assignments,
  angles and shifts. `--continue` resumes from the latest one.
- `final_solution.npz`: the final class averages, assignments, angles, shifts and the indices of
  the particles in the STAR file.
- `final_class_averages.png`: the final class averages.

## Simulating data

```bash
simulate_data --config simulation.yaml
```

A minimal `simulation.yaml`:

```yaml
path_to_volume_parametrization: /path/to/volume.mrc   # or an atomic model (.pdb or .cif)
path_to_relion_project: ./simulated
path_to_starfile: ./simulated/particles.star
number_of_images: 10000
images_per_file: 1000
pixel_size: 1.5
box_size: 128
noise_snr: 0.1
```

Offsets, defocus, astigmatism, B-factor and SNR can be given as a single value or as a `[min, max]`
range to sample from. Rotations are uniform over SO(3) by default; `rotation_distribution:
non-uniform` concentrates part of the viewing directions around a preferred direction.

## License

`hartigan_2dclass` is distributed under the MIT License. See [LICENSE](LICENSE).

## Citation

If you use `hartigan_2dclass`, please cite our paper:

```bibtex
@unpublished{hr2d,
  title  = {The Case for Greed in Cryo-EM 2D Classification},
  author = {Silva-S{\'a}nchez, David and Yadgar, Roey and Lederman, Roy R.},
  note   = {Under review},
  year   = {2026},
}
```

## Contact

Please submit any bug reports, feature requests, or general feedback as a GitHub issue or
discussion.

## Contributing

If you are contributing to this project, please install the package with the following command:

```bash
pip install -e ".[dev]"
```

This installs the development dependencies, the most important being `ruff`, `pre-commit` and
`pytest`. After installation, activate your environment and install the `pre-commit` hooks:

```bash
pre-commit install
```

Make sure that your code is formatted and passes the tests before opening a pull request:

```bash
pre-commit run --all-files
pytest tests
```
