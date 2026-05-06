import cryojax.ndimage as cxim
import jax.numpy as jnp
import matplotlib.pyplot as plt


def _plot_class_averages(class_averages_as_array, assignments, filename, is_fft=True):
    n_classes = class_averages_as_array.shape[0]
    class_averages_as_array = class_averages_as_array.copy()

    if is_fft:
        class_averages_as_array = cxim.ifftn(class_averages_as_array, axes=(-2, -1)).real

    n_cols = 10
    n_rows = (n_classes + n_cols - 1) // n_cols

    fig, ax = plt.subplots(n_rows, n_cols, figsize=(n_cols * 3, n_rows * 3))

    populations = jnp.bincount(assignments, minlength=n_classes)

    sort_idxs = jnp.argsort(populations, descending=True)

    for i in range(n_classes):
        ax.flatten()[i].imshow(class_averages_as_array[sort_idxs[i]], cmap="gray_r")
        ax.flatten()[i].set_title(f"{populations[sort_idxs[i]]} ptcls")
        ax.flatten()[i].axis("off")

    if n_classes < n_rows * n_cols:
        for j in range(n_classes, n_rows * n_cols):
            ax.flatten()[j].axis("off")
    # do not show the plot, just save it
    plt.savefig(filename)
    plt.close(fig)
