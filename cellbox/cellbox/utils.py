"""
Utility functions: loss computation, timing, and hashing.
"""

import time
import hashlib
import json
import jax.numpy as jnp
from typing import Any


def loss(yhat, y_gold, W, l1=0.0, l2=0.0, weight=1.0):
    """Compute the training loss.

    Args:
        yhat: Predicted values [batch, n_x].
        y_gold: Ground truth [batch, n_x].
        W: Masked weight matrix (for regularization).
        l1: L1 regularization strength.
        l2: L2 regularization strength.
        weight: Loss weight (scalar or array matching y_gold shape).

    Returns:
        (total_loss, mse_loss) tuple of JAX scalars.
    """
    loss_mse = jnp.mean(jnp.square(y_gold - yhat) * jnp.abs(weight))
    l1_loss = l1 * jnp.sum(jnp.abs(W))
    l2_loss = l2 * jnp.sum(jnp.square(W))
    return loss_mse + l1_loss + l2_loss, loss_mse


class TimeLogger:
    """Measures and logs elapsed time."""

    def __init__(self, time_logger_step: int = 1, hierachy: int = 1) -> None:
        self.time_logger_step = time_logger_step
        self.step_count = 0
        self.hierachy = hierachy
        self.time = time.time()

    def log(self, s: str) -> None:
        if self.step_count % self.time_logger_step == 0:
            print("#" * 4 * self.hierachy, " ", s,
                  "  --time elapsed: %.2f" % (time.time() - self.time))
            self.time = time.time()
            self.step_count += 1


def md5(obj: Any) -> str:
    """Returns an MD5 hash string of the object's attributes."""
    key = json.dumps(vars(obj), sort_keys=True)
    return hashlib.md5(key.encode()).hexdigest()
