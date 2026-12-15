"""Physical inputs to state and gate fidelities. The measured output can have leakage."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from quchip.algebra.array import array_kernel
from quchip.utils.jax_utils import concrete_array_module, raise_if

_SINGLE_TOL = 8 * float(np.finfo(np.float32).eps)


def _input(value: Any) -> tuple[Any, bool]:
    """Promote before taking products, retaining the precision of the supplied amplitudes."""
    raw = array_kernel().to_array(value)
    xp = concrete_array_module(raw)
    # A normalized single-precision vector can miss unit squared norm by several ulps
    # after promotion. The same rounding affects overlaps between columns of a unitary.
    return xp.asarray(raw, dtype=complex), raw.dtype in (np.float32, np.complex64)


def unitary_target(value: Any, dimension: int, *, tolerance: float = 1e-8) -> Any:
    """Check the reference gate, including its column overlaps, before computing a score."""
    matrix, single = _input(value)
    tol = _SINGLE_TOL if single else tolerance
    if dimension < 1 or matrix.shape != (dimension, dimension):
        raise ValueError(f"The target has shape {matrix.shape}. Expected a unitary of shape {(dimension, dimension)}.")
    xp = concrete_array_module(matrix)
    with np.errstate(invalid="ignore", over="ignore"):
        gram = matrix.conj().T @ matrix
    residual = gram - xp.eye(dimension)
    raise_if(~xp.all(xp.abs(residual) <= tol),
             lambda: ValueError("The target must be a finite unitary matrix."))
    # One polar iteration squares the accepted residual before these columns enter a circuit.
    return matrix - 0.5 * (matrix @ residual)


def register_state(value: Any, dimension: int) -> Any:
    """Check a register input or reference state and remove accepted input roundoff."""
    state, single = _input(value)
    tol = _SINGLE_TOL if single else 1e-10
    xp = concrete_array_module(state)
    if state.shape == (dimension, 1):
        state = state[:, 0]
    if state.shape == (dimension,):
        with np.errstate(invalid="ignore", over="ignore"):
            norm2 = xp.vdot(state, state).real
        raise_if(~(xp.abs(norm2 - 1) <= tol), lambda: ValueError("A register ket must be finite and have unit norm."))
        state = state / xp.sqrt(norm2)
    elif state.shape == (dimension, dimension):
        with np.errstate(invalid="ignore", over="ignore"):
            valid = xp.all(xp.abs(state - state.conj().T) <= tol) & (xp.abs(xp.trace(state) - 1) <= tol)
        raise_if(~valid, lambda: ValueError("A register density matrix must be finite and Hermitian with trace one."))
        state = (state + state.conj().T) / 2
        values, vectors = xp.linalg.eigh(state)
        raise_if(~(values[0] >= -tol),
                 lambda: ValueError("A register density matrix must be positive semidefinite."))
        # Remove just the negative part in the input coordinates. A numerical rank cutoff
        # here could erase an unrelated, small population that survives postselection.
        threshold = -dimension * np.finfo(float).eps * values[-1]
        if xp is jnp or values[0] < threshold:
            negative = (vectors * xp.where(values < threshold, values, 0)) @ vectors.conj().T
            # The correction vanishes along physical fixed-rank paths. Differentiating the
            # roundoff itself would differentiate arbitrary eigenvectors at a degeneracy.
            state = state - (jax.lax.stop_gradient(negative) if xp is jnp else negative)
        state = state / xp.trace(state).real
    else:
        raise ValueError(f"The register state has shape {state.shape}. Expected a ket of length {dimension} "
                         f"or a density matrix of shape {(dimension, dimension)}.")
    return state


def _root_parts(matrix: Any, xp: Any) -> tuple[Any, Any, Any]:
    """Separate the nonnegative square roots from the eigenvectors, cutting negative roundoff."""
    values, vectors = xp.linalg.eigh((matrix + matrix.conj().T) / 2)
    cutoff = len(matrix) * np.finfo(float).eps * values[-1]
    roots = xp.sqrt(xp.where(values > cutoff, values, 0))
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


def _root(matrix: Any) -> Any:
    return _root_parts(matrix, np)[0] if concrete_array_module(matrix) is np else _traced_root(matrix)


def density_factor(state: Any) -> Any:
    """Return A with AA† = ρ. Scale out the populations before resolving the numerical rank."""
    xp = concrete_array_module(state)
    state = xp.asarray(state, dtype=complex)
    populations = xp.diag(state).real
    scale = xp.sqrt(xp.where(populations > 0, populations, 1))
    # Even tiny negative eigenvalues can become large after diagonal scaling. Only resolve
    # the rank in those coordinates if the scaled matrix is positive to working precision.
    scale = xp.maximum(scale, xp.max(xp.abs(state), axis=1))
    scaled = state / scale[:, None] / scale[None, :]
    stable = xp.linalg.eigvalsh((scaled + scaled.conj().T) / 2)[0] >= -len(state) ** 2 * np.finfo(float).eps
    scale = xp.where(stable, scale, 1)
    # Any fixed positive diagonal scaling gives a valid factor, including for a varying state.
    if xp is jnp:
        scale = jax.lax.stop_gradient(scale)
    return scale[:, None] * _root(state / scale[:, None] / scale[None, :])


def mixed_fidelity(state: Any, target: Any) -> Any:
    """Return the squared trace norm of B†A for ρ = AA† and σ = BB†, retaining the measured weight."""
    xp = concrete_array_module(state, target)
    singular = xp.linalg.svd(density_factor(target).conj().T @ density_factor(state), compute_uv=False)
    return xp.sum(singular) ** 2
