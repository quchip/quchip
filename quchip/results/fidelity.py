"""Physical inputs to state and gate fidelities. The measured output can have leakage."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from quchip.utils.jax_utils import concrete_array_module, raise_if


def _input(value: Any, tolerance: float) -> tuple[Any, float]:
    """Promote before taking products, retaining the precision of the supplied amplitudes."""
    xp = concrete_array_module(value)
    raw = xp.asarray(value)
    # A normalized single-precision vector can miss unit squared norm by several ulps
    # after promotion. The same rounding affects overlaps between columns of a unitary.
    if raw.dtype in (np.float32, np.complex64):
        tolerance = 8 * float(np.finfo(np.float32).eps)
    array = xp.asarray(raw, dtype=complex)
    return array, tolerance


def unitary_target(value: Any, dimension: int, *, tolerance: float = 1e-8) -> Any:
    """Check the reference gate, including its column overlaps, before computing a score."""
    matrix, tol = _input(value, tolerance)
    if dimension < 1 or matrix.shape != (dimension, dimension):
        raise ValueError(f"The target has shape {matrix.shape}. Expected a unitary of shape {(dimension, dimension)}.")
    xp = concrete_array_module(matrix)
    with np.errstate(invalid="ignore", over="ignore"):
        gram = matrix.conj().T @ matrix
    raise_if(~xp.all(xp.abs(gram - xp.eye(dimension)) <= tol),
             lambda: ValueError("The target must be a finite unitary matrix."))
    return matrix


def register_state(value: Any, dimension: int) -> Any:
    """Check a register input or reference state without rescaling its amplitudes."""
    state, tol = _input(value, 1e-10)
    xp = concrete_array_module(state)
    if state.shape == (dimension, 1):
        state = state[:, 0]
    if state.shape == (dimension,):
        with np.errstate(invalid="ignore", over="ignore"):
            norm2 = xp.vdot(state, state).real
        raise_if(~(xp.abs(norm2 - 1) <= tol), lambda: ValueError("A register ket must be finite and have unit norm."))
    elif state.shape == (dimension, dimension):
        valid = (xp.all(xp.abs(state - state.conj().T) <= tol) & (xp.abs(xp.trace(state) - 1) <= tol))
        raise_if(~valid, lambda: ValueError("A register density matrix must be finite and Hermitian with trace one."))
        raise_if(~(xp.linalg.eigvalsh(state)[0] >= -tol),
                 lambda: ValueError("A register density matrix must be positive semidefinite."))
    else:
        raise ValueError(f"The register state has shape {state.shape}. Expected a ket of length {dimension} "
                         f"or a density matrix of shape {(dimension, dimension)}.")
    return state


def _root_parts(matrix: Any, xp: Any) -> tuple[Any, Any, Any]:
    """Separate the nonnegative square roots from the eigenvectors, cutting negative roundoff."""
    values, vectors = xp.linalg.eigh((matrix + matrix.conj().T) / 2)
    roots = xp.sqrt(xp.maximum(values, 0))
    return (vectors * roots) @ vectors.conj().T, roots, vectors


@jax.custom_jvp
def _traced_root(matrix: Any) -> Any:
    return _root_parts(matrix, jnp)[0]


@_traced_root.defjvp
def _root_derivative(primals: Any, tangents: Any) -> tuple[Any, Any]:
    """Differentiate R² = ρ on fixed rank without differentiating tied eigenvectors."""
    (matrix,), (tangent,) = primals, tangents
    root, roots, vectors = _root_parts(matrix, jnp)
    # In the eigenbasis of R, R dR + dR R = dρ divides by sums of roots.
    # A fixed-rank tangent has no component within the joint null space.
    sums = roots[:, None] + roots[None, :]
    change = vectors.conj().T @ ((tangent + tangent.conj().T) / 2) @ vectors
    derivative = change / jnp.where(sums > 0, sums, jnp.inf)
    return root, vectors @ derivative @ vectors.conj().T


def mixed_fidelity(state: Any, target: Any) -> Any:
    """Return the squared trace norm of √σ √ρ, keeping the weight of the measured state."""
    xp = concrete_array_module(state, target)

    def root(matrix: Any) -> Any:
        return _root_parts(matrix, np)[0] if xp is np else _traced_root(matrix)

    singular = xp.linalg.svd(root(target) @ root(state), compute_uv=False)
    return xp.sum(singular) ** 2
