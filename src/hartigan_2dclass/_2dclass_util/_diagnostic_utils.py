import cryojax.ndimage as cxim
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib import rcParams


color1 = "#1f77b4"
color2 = "#fe6100"

sns.set_context("paper")
sns.set_style("white")

rcParams["font.family"] = "sans-serif"
# set font size
fs1 = 28
fs2 = 23
rcParams["font.size"] = fs1
rcParams["axes.labelsize"] = fs1
rcParams["axes.titlesize"] = fs1
rcParams["xtick.labelsize"] = fs1
rcParams["ytick.labelsize"] = fs1
rcParams["legend.fontsize"] = fs2


def plot_class_averages(
    class_averages_as_array,
    assignments,
    filename=None,
    padding_factor=1.0,
    is_fft=True,
    sorts_by_population=True,
):
    n_classes = class_averages_as_array.shape[0]
    class_averages_as_array = class_averages_as_array.copy()

    if is_fft:
        class_averages_as_array = jnp.fft.irfftn(
            class_averages_as_array, axes=(-2, -1)
        ).real

    if padding_factor > 1.0:
        original_shape = (
            int(class_averages_as_array.shape[1] / padding_factor),
            int(class_averages_as_array.shape[2] / padding_factor),
        )
        batch_crop_to_shape = jax.vmap(cxim.crop_to_shape, in_axes=(0, None))
        class_averages_as_array = batch_crop_to_shape(
            class_averages_as_array, original_shape
        )

    n_cols = min(10, n_classes)
    n_rows = (n_classes + n_cols - 1) // n_cols

    fig, ax = plt.subplots(
        n_rows, n_cols, figsize=(n_cols * 3, n_rows * 3), layout="constrained"
    )

    populations = jnp.bincount(assignments, minlength=n_classes)

    if sorts_by_population:
        sort_idxs = jnp.argsort(populations, descending=True)
    else:
        sort_idxs = jnp.arange(n_classes)

    for i in range(n_classes):
        ax.flatten()[i].imshow(class_averages_as_array[sort_idxs[i]], cmap="gray_r")
        ax.flatten()[i].set_title(f"{populations[sort_idxs[i]]} ptcls")
        ax.flatten()[i].axis("off")

    if n_classes < n_rows * n_cols:
        for j in range(n_classes, n_rows * n_cols):
            ax.flatten()[j].axis("off")
    # do not show the plot, just save it
    if filename is not None:
        plt.savefig(filename, dpi=300, bbox_inches="tight")
        plt.close(fig)
    return
