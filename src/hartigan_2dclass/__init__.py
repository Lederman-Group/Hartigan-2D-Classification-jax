# import jax as _jax

# Run the library in double precision by default: the incremental class-average
# update (add/remove a sample) accumulates in a running sum, and in float32 the
# subtraction suffers catastrophic cancellation -- (1 + eps) - 1 = 0 -- which
# desyncs it from a from-scratch recompute. Heavy operations (e.g. the grid
# search) opt back down to float32 locally via `with jax.enable_x64(False)`.
# _jax.config.update("jax_enable_x64", True)

from . import (
    operators as operators,
    utils as utils,
)
from ._2dclass import (
    BatchHartigan2DClass as BatchHartigan2DClass,
    Hartigan2DClass as Hartigan2DClass,
    Lloyd2DClass as Lloyd2DClass,
)
from ._2dclass_util import (
    Class2DAveraging as Class2DAveraging,
    Class2DToolbox as Class2DToolbox,
    convert_class_averages_to_array as convert_class_averages_to_array,
    DatasetPreprocessor as DatasetPreprocessor,
    HartiganClassAssignment as HartiganClassAssignment,
    HartiganHierarchicalSE3Search as HartiganHierarchicalSE3Search,
    LloydClassAssignment as LloydClassAssignment,
    LloydHierarchicalSE3Search as LloydHierarchicalSE3Search,
    plot_class_averages as plot_class_averages,
    plot_class_averages_from_carry as plot_class_averages_from_carry,
)
from .hartigan_2dclass_version import __version__


__all__ = ["__version__", "KMeans"]
