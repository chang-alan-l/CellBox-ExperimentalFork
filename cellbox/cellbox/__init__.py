"""
CellBox: differentiable ODE-based perturbation response modeling.

Built on JAX and diffrax for fast, differentiable ODE solving.
"""
from cellbox.config import Config
from cellbox import model
from cellbox import kernel
from cellbox import dataset
from cellbox import train
from cellbox import utils
from cellbox.version import __version__, VERSION, get_msg

get_msg()
