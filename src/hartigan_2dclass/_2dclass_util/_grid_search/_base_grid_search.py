import abc

import equinox as eqx


class AbstractGridSearch(eqx.Module, strict=True):
    """Base class for coarse-to-fine grid searches.

    A grid search evaluates candidates on a coarse grid, keeps the best few,
    refines the grid around them, and repeats. Concrete subclasses implement
    `search`, which drives that loop for a particular parameter space (e.g.
    in-plane rotations, translations).
    """

    @abc.abstractmethod
    def search(self, *args, **kwargs):
        raise NotImplementedError
