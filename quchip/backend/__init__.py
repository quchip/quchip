"""Backend selection and concrete backend implementations.

quchip ships two backends:

* :class:`QuTiPBackend`: CPU, ``qutip.Qobj`` operators, process-parallel sweeps
  with loky. Default backend.
* :class:`DynamiqsBackend`: JAX/dynamiqs, fully differentiable, native ``vmap``
  batched solves. Optional extra (``pip install "quchip[dynamiqs]"``).

The public entry points are :func:`get_default_backend` /
:func:`set_default_backend` / :func:`reset_default_backend`.

Example
-------
>>> from quchip.backend import get_default_backend, set_default_backend
>>> backend = get_default_backend()  # QuTiPBackend by default
>>> set_default_backend("dynamiqs")   # doctest: +SKIP
"""
# Engine internals scope a backend to a single assembly pass with
# `quchip.algebra.algebra_context`.

from __future__ import annotations

import importlib
import importlib.util
import sys

from quchip.algebra.containers import EigensystemData
from quchip.algebra.context import scoped_algebra
from quchip.algebra.dims import (
    compute_two_body_permutation,
    default_solver_steps,
    normalize_dims_from_list,
    validate_two_body_indices,
)
from quchip.backend.containers import (
    BatchSolveError,
    DeferredBatch,
    EagerBatch,
    PreparedBatch,
    PreparedHamiltonian,
    SolverResult,
    SteadyStateSolverResult,
    VmappedBatch,
)
from quchip.backend.protocol import Backend, Operator, State
from quchip.utils.optional import import_optional

__all__ = [
    "Backend",
    "Operator",
    "State",
    "SolverResult",
    "BatchSolveError",
    "SteadyStateSolverResult",
    "PreparedHamiltonian",
    "PreparedBatch",
    "EagerBatch",
    "VmappedBatch",
    "DeferredBatch",
    "EigensystemData",
    "compute_two_body_permutation",
    "default_solver_steps",
    "normalize_dims_from_list",
    "validate_two_body_indices",
    "QuTiPBackend",
    "get_default_backend",
    "set_default_backend",
    "reset_default_backend",
]

# Name -> (module, class). Kept lazy so `import quchip` works without dynamiqs.
_LAZY_BACKENDS: dict[str, tuple[str, str]] = {
    "qutip": ("quchip.backend.qutip", "QuTiPBackend"),
    "dynamiqs": ("quchip.backend.dynamiqs", "DynamiqsBackend"),
}
_default_backend: Backend | None = None


def _resolve_backend_class(name: str) -> type[Backend]:
    """Import and return the backend class registered under *name*.

    Emits a clear install hint when the optional dynamiqs/JAX stack is
    missing rather than surfacing the raw ``ImportError``.
    """
    module_spec = _LAZY_BACKENDS.get(name)
    if module_spec is None:
        raise ValueError(f"Unknown backend '{name}'. Available: {list(_LAZY_BACKENDS)}")

    module_name, class_name = module_spec
    if name == "dynamiqs":
        module = import_optional(module_name, caller="DynamiqsBackend", extra="dynamiqs", library="dynamiqs and JAX")
    else:
        module = importlib.import_module(module_name)
    return getattr(module, class_name)


# One shared instance per backend *class*. Backend-side caches (e.g. the
# dynamiqs jitted-solve cache) live on the instance, so handing out a fresh
# instance per ``backend="dynamiqs"`` call would recompile on every solve of
# a gradient loop. Keying on the resolved class (not the name) keeps name
# resolution lazy — a re-registered or patched backend class resolves fresh
# — while repeated coercions of the same class share one instance. The
# default of ``get_default_backend`` is the shared QuTiP instance.
_class_instances: dict[type, Backend] = {}


def coerce_backend(backend: str | Backend) -> Backend:
    """Resolve a backend name to its shared per-class instance, or pass an instance through.

    Parameters
    ----------
    backend : {"qutip", "dynamiqs"} or Backend
        Backend name or instance.
    """
    if isinstance(backend, str):
        cls = _resolve_backend_class(backend)
        instance = _class_instances.get(cls)
        if instance is None:
            instance = cls()
            _class_instances[cls] = instance
        return instance
    if isinstance(backend, Backend):
        return backend
    raise TypeError(f"Expected str or Backend instance, got {type(backend).__name__}")


def get_default_backend() -> Backend:
    """Return the active default backend.

    Returns, in this order, the backend of the nearest
    :func:`~quchip.algebra.context.algebra_context`, the user-set default from
    :func:`set_default_backend`, or the shared :class:`QuTiPBackend`, which
    ``backend="qutip"`` also names.
    """
    override = scoped_algebra()
    if isinstance(override, Backend):
        return override

    if _default_backend is None:
        return coerce_backend("qutip")
    return _default_backend


def default_backend_if_installed() -> Backend | None:
    """Return the default backend, or None on an install without QuTiP.

    The default backend is the one that :func:`set_default_backend` selected,
    or the shared :class:`QuTiPBackend`. Unlike :func:`get_default_backend`,
    this function reads no scope and raises no ``ImportError``.
    """
    return qutip_if_installed() if _default_backend is None else _default_backend


def qutip_installed() -> bool:
    """Return if QuTiP is installed, without loading it."""
    # A missing library is found without a new import attempt on every call.
    return sys.modules.get("qutip") is not None or importlib.util.find_spec("qutip") is not None


def qutip_if_installed() -> Backend | None:
    """Return the shared :class:`QuTiPBackend`, or None on an install without QuTiP."""
    return coerce_backend("qutip") if qutip_installed() else None


def selected_default_backend() -> Backend | None:
    """Return the backend that :func:`set_default_backend` selected, or None when it selected none.

    Unlike :func:`get_default_backend`, this function loads no solver library.
    """
    return _default_backend


def set_default_backend(backend: str | Backend) -> None:
    """Set the default backend for later calculations.

    Parameters
    ----------
    backend : {"qutip", "dynamiqs"} or Backend
        Backend name or instance. A chip-specific backend or a scoped
        calculation override takes precedence. ``"dynamiqs"`` requires the
        optional ``quchip[dynamiqs]`` dependencies.

    Raises
    ------
    ValueError
        The backend name is unknown.
    TypeError
        The value is neither a name nor a Backend instance.
    """
    global _default_backend
    _default_backend = coerce_backend(backend)


def reset_default_backend() -> None:
    """Clear the default backend. The next :func:`get_default_backend` returns the shared QuTiP backend."""
    global _default_backend
    _default_backend = None


def __getattr__(name: str):
    if name == "QuTiPBackend":
        return _resolve_backend_class("qutip")
    raise AttributeError(f"module 'quchip.backend' has no attribute {name!r}")
