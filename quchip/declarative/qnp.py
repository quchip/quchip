"""Trace-safe numeric namespace for declarative model authors.

Use ``qnp`` in ``value()``, ``local_hamiltonian()`` and ``interaction()``
to keep expressions JAX-traceable. It re-exports
`jax.numpy <https://docs.jax.dev/en/latest/jax.numpy.html>`_. For example,
``qnp.sin(x)`` evaluates the sine of a traced angle in radians.
"""

from __future__ import annotations

import jax.numpy as _jnp

from jax.numpy import *  # noqa: F403

__all__ = [name for name in dir(_jnp) if not name.startswith("_")]
