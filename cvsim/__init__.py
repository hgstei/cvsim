"""cvsim — fast 1-D finite-difference cyclic voltammetry simulator."""

from ._core import simulate_cv
import numpy as np
import matplotlib.pyplot as plt

__version__ = "0.1.0"
__author__  = "Hans-Georg Steinrück"
__email__   = "hansgeorgsteinrueck@gmail.com"

__all__ = ["simulate_cv", "np", "plt"]
