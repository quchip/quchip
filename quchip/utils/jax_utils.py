"""Helpers for tracer detection and array-namespace dispatch that quchip modules share.

JAX is a required dependency of quchip (see ``pyproject.toml``).
"""
# Because JAX is a required dependency, these helpers import JAX
# unconditionally.

from __future__ import annotations

import warnings
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from typing import Any, Callable, TypeVar, cast

import jax
from jax.core import Tracer
from jax.tree_util import tree_leaves
import jax.numpy as jnp
import numpy as np

try:
    from jax.extend.core import get_opaque_trace_state
except ImportError:  # JAX before 0.10 exports it only from jax.core.
    from jax.core import get_opaque_trace_state  # type: ignore[attr-defined, no-redef, unused-ignore]


T = TypeVar("T")
# The trace state of the import, which is that of code outside every JAX transformation.
_NO_TRACE = get_opaque_trace_state()


def contains_tracer(pytree: Any) -> bool:
    """Return ``True`` if *pytree* has a :class:`jax.core.Tracer` leaf.

    It covers all built-in JAX transforms, because ``jit``, ``vmap``, ``grad``,
    ``linearize``, ``pmap``, and their composition all make subclasses of
    :class:`jax.core.Tracer`.
    """
    for leaf in tree_leaves(pytree):
        if isinstance(leaf, Tracer):
            return True
    return False


def raise_if(invalid: Any, error: Callable[..., Exception], *values: Any) -> None:
    """Raise ``error(*values)`` when ``invalid`` holds, also inside ``jax.jit``.

    A traced check runs through :func:`jax.experimental.io_callback`, which
    also survives callers that request only a gradient. The values reach
    ``error`` as concrete arrays there. Inside ``jit``, the exception reaches
    the caller as a JAX runtime error with the same message, so only an eager
    check raises the type that ``error`` returns.
    """
    def check(flag: Any, *concrete: Any) -> None:
        if bool(flag):
            raise error(*concrete)

    if contains_tracer((invalid, values)):
        jax.experimental.io_callback(
            check, None, jax.lax.stop_gradient(invalid), *(jax.lax.stop_gradient(value) for value in values),
        )
    else:
        check(invalid, *values)


def array_namespace(array: Any) -> Any:
    """Return the namespace of the array (``jax.numpy`` or ``numpy``)."""
    # As the single source of truth for array-namespace dispatch,
    # array_namespace keeps the dispatch logic the same in the engine, control,
    # and analysis layers.
    namespace = getattr(array, "__array_namespace__", None)
    if callable(namespace):
        return namespace()
    return np


def squared_magnitude(values: Any) -> Any:
    """Return ``|z|²`` as ``Re(z z*)`` in the namespace of ``values``.

    The value equals ``abs(z) ** 2``. JAX gives that form a NaN second
    derivative where a complex entry is exactly zero, e.g. an unpopulated level
    of a saved initial state. This form keeps every derivative finite.
    """
    xp = array_namespace(values)
    return xp.real(values * xp.conj(values))


def is_jax_namespace(xp: Any) -> bool:
    """Return ``True`` if *xp* is ``jax.numpy`` (by module name)."""
    return getattr(xp, "__name__", "").startswith("jax")


def is_jax_array(array: Any) -> bool:
    """Return ``True`` if *array* uses ``jax.numpy`` as its namespace."""
    return is_jax_namespace(array_namespace(array))


def select_array_module(prefer_jax: bool) -> Any:
    """Return ``jax.numpy`` if *prefer_jax* is true, else NumPy."""
    return jnp if prefer_jax else np


def concrete_array_module(*values: Any) -> Any:
    """Return NumPy when all values are concrete, and ``jax.numpy`` when a value is traced.

    Concrete arithmetic on the host compiles no XLA programs, whereas each
    eager JAX operation on a new shape compiles one.
    """
    return select_array_module(contains_tracer(values))


def maybe_concrete_scalar(value: Any) -> float | None:
    """Return a Python ``float`` if *value* is a concrete, real-valued 0-d scalar, else ``None``.

    For a tracer, a non-scalar, or a complex or other value that cannot convert
    to float, it returns ``None`` instead of a ``float`` or an error. Callers
    therefore treat complex-valued input like traced input, and skip the
    concrete validation check rather than run it on a lossy cast.
    """
    # Device, drive, and envelope constructors use maybe_concrete_scalar to
    # examine parameters that can be JAX tracers.
    if value is None:
        return None
    try:
        array = np.asarray(value)
    except Exception:
        return None
    if array.ndim != 0:
        return None
    try:
        return float(array)
    except (TypeError, ValueError):
        # 0-d object arrays (e.g. an envelope or other non-numeric payload
        # passed as a declared parameter) are not concrete scalars.
        return None


def staging() -> bool:
    """Return True inside ``jax.jit``, where JAX stages every operation, also on concrete values."""
    # The comparison costs a hundredth of the array, and settles every call outside a transformation.
    return get_opaque_trace_state() != _NO_TRACE and isinstance(jnp.zeros(()), Tracer)


def numbers_of(fn: Callable[..., T], /, *args: Any, **kwargs: Any) -> T:
    """Return ``fn(*args, **kwargs)``, with each operation on numbers evaluated at once, also inside ``jax.jit``.

    Inside ``jax.jit``, JAX stages every operation, also an operation on
    numbers, and a cache of a chip with numbers would keep its tracers. Inside
    :func:`jax.ensure_compile_time_eval`, an operation whose inputs are all
    numbers gives numbers, and an operation with a traced input is staged as
    usual. ``fn`` runs in the caller's thread, under the caller's JAX
    configuration. A cache that stores the result reuses it under the
    configuration of the call that computed it, so a later call under another
    one, such as another ``jax.default_prng_impl``, gets the stored value.

    Under another algebra than the array kernel, ``fn`` runs in the trace as
    usual: an equinox check runs its error callback while JAX traces inside the
    context, so dynamiqs operators cannot be built there.
    """
    from quchip.algebra.array import array_kernel
    from quchip.algebra.context import active_algebra

    # Outside jax.jit the context would add nothing, and it would run a jitted function one operation at a time.
    if not staging() or active_algebra() is not array_kernel():
        return fn(*args, **kwargs)
    with jax.ensure_compile_time_eval():
        return fn(*args, **kwargs)


def outside_trace(fn: Callable[..., T], /, *args: Any, **kwargs: Any) -> T:
    """Return ``fn(*args, **kwargs)``, computed outside any JAX trace.

    Inside ``jax.jit``, JAX stages every operation, also on concrete values.
    Work that does not depend on the traced inputs would then run again on
    every call of the compiled function, and a cache could not keep its
    result. JAX keeps its trace state per thread, so a worker thread computes
    ``fn`` eagerly, on the caller's default device. ``fn`` must not read a
    traced value. Warnings that ``fn`` raises are raised again in the calling
    thread. The worker does not have the JAX configuration that a context
    manager sets in the caller's thread, such as ``jax.default_prng_impl``.
    quchip uses it for the fixed work of a gate set, which builds and runs
    solves that cannot run inside :func:`numbers_of`.
    """
    if not staging():
        return fn(*args, **kwargs)
    from quchip.utils.stack import user_stacklevel

    # jax.ensure_compile_time_eval() cannot replace the thread: a dynamiqs solve inside it fails the equinox check
    # that its save times ascend (JAX 0.11, equinox 0.13). A ``with jax.default_device()`` block also holds per
    # thread, so the worker enters the caller's.
    # JAX reads a flag that has a context manager as an attribute of jax.config, which Config does not declare.
    device = cast(Any, jax.config).jax_default_device

    def call() -> tuple[T, list[warnings.WarningMessage]]:
        with warnings.catch_warnings(record=True) as caught, jax.default_device(device):
            warnings.simplefilter("always")
            return fn(*args, **kwargs), caught

    pool = ThreadPoolExecutor(max_workers=1)
    try:
        # The worker runs in the caller's context, so an open algebra scope holds in it.
        result, caught = pool.submit(copy_context().run, call).result()
    finally:
        pool.shutdown(wait=False)
    for item in caught:
        warnings.warn(item.message, item.category, stacklevel=user_stacklevel())
    return result
