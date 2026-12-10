"""Signal programs: the scalar time dependence of drives and couplings.

The subclasses of :class:`SignalNode` (:class:`Constant`,
:class:`EnvelopeRef`, :class:`Window`, :class:`Shift`, :class:`Scale`,
:class:`PolarScale`, :class:`Add`, :class:`Multiply`, :class:`Conjugate`,
:class:`RealPart`, :class:`Carrier`) describe, purely functionally, a
time-dependent scalar coefficient ``f(t) : ℝ → ℂ``. Every sweepable leaf
(envelope parameters, amplitudes, phases, and carrier frequencies) is a pytree
leaf, so the whole program is differentiable through JAX.
:class:`ScalarModulation` marks a program as the time dependence of a resolved
term, and :func:`decompose_carrier_bands` rewrites a program into carrier
bands. Carrier frequencies are in angular units (rad/ns).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, ClassVar, Literal, TypeAlias, cast

import jax
import jax.numpy as jnp
import jax.tree_util as jtu
import numpy as np

from quchip.utils.jax_utils import is_jax_namespace, maybe_concrete_scalar
from quchip.utils.values import capture_solve_input

if TYPE_CHECKING:
    from quchip.control.envelopes import Envelope
    from quchip.declarative.dynamics import TimeCoefficient

# ── Signal Program AST ──────────────────────────────────────────────
#
# Every node is a frozen dataclass subclassing SignalNode. Defining the
# subclass is the *only* step needed to add a node: pytree registration,
# child traversal, rebuilding, pointwise evaluation, and carrier-band
# decomposition all derive from the class itself (its dataclass fields
# plus its ``evaluate`` / ``bands`` methods). See :class:`SignalNode`.


def _pytree_field_names(cls: type) -> tuple[str, ...]:
    """Collect a node's dataclass field names in definition order.

    Walks the MRO base-first (mirroring how ``@dataclass`` orders
    inherited fields) and skips ``ClassVar`` declarations and private
    names. Runs at class-creation time, before the ``@dataclass``
    decorator has produced ``dataclasses.fields`` metadata, so it reads
    ``__annotations__`` directly.
    """
    names: list[str] = []
    for klass in reversed(cls.__mro__):
        for name, annotation in getattr(klass, "__annotations__", {}).items():
            if name.startswith("_") or "ClassVar" in str(annotation):
                continue
            if name not in names:
                names.append(name)
    return tuple(names)


class SignalNode:
    """Base class for signal-program AST nodes.

    A node describes a time-dependent scalar ``f(t) : ℝ → ℂ``. Subclasses:

    * are ``@dataclass(frozen=True)``. Every dataclass field is a JAX pytree
      child. Defining a subclass registers it automatically, so any sweepable
      field is differentiable.
    * name the fields that hold child nodes (or tuples of child nodes) in
      ``_signal_child_fields``. This attribute supplies generic traversal
      (:meth:`signal_children`) and rewriting (:meth:`rebuild_children`).
    * implement :meth:`evaluate`, the pointwise semantics of the node.
    * override :meth:`bands` when (and only when) the node interacts with
      :class:`Carrier` leaves. The default treats any carrier-free subtree as a
      single zero-frequency band, which is exact for every envelope-like node.
    """

    _signal_child_fields: ClassVar[tuple[str, ...]] = ()

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        names = _pytree_field_names(cls)

        def flatten(obj: Any) -> tuple[tuple[Any, ...], tuple]:
            return tuple(getattr(obj, name) for name in names), ()

        def unflatten(_aux: tuple, children: tuple) -> Any:
            return cls(**dict(zip(names, children)))

        jtu.register_pytree_node(cls, flatten, unflatten)

    def signal_children(self) -> tuple[SignalNode, ...]:
        """Return this node's child nodes (flattening tuple-valued fields)."""
        out: list[SignalNode] = []
        for name in self._signal_child_fields:
            value = getattr(self, name)
            if isinstance(value, tuple):
                out.extend(value)
            else:
                out.append(value)
        return tuple(out)

    def rebuild_children(self, transform: Any) -> SignalNode:
        """Reconstruct this node with *transform* applied to each child.

        Non-child fields are preserved, and nodes without children pass through
        unchanged.

        Parameters
        ----------
        transform : callable
            Function applied to every direct signal child.
        """
        if not self._signal_child_fields:
            return self
        updates: dict[str, Any] = {}
        for name in self._signal_child_fields:
            value = getattr(self, name)
            if isinstance(value, tuple):
                updates[name] = tuple(transform(child) for child in value)
            else:
                updates[name] = transform(value)
        # Every concrete node is a frozen dataclass; the base class is not,
        # which is all mypy objects to here.
        return replace(self, **updates)  # type: ignore[type-var]

    def evaluate(self, t: Any, *, xp: Any) -> Any:
        """Evaluate the node in a selected array namespace.

        Parameters
        ----------
        t : scalar or array_like
            Evaluation times in ns.
        xp : module
            NumPy-like array namespace.
        """
        raise NotImplementedError(
            f"{type(self).__name__} must implement evaluate(t, xp=...)."
        )

    def bands(self) -> tuple[CarrierBand, ...]:
        """Rewrite this subtree into carrier-normalized bands.

        By default, a carrier-free subtree is exactly one zero-frequency band
        whose envelope is the subtree itself. Nodes whose subtrees can contain
        :class:`Carrier` leaves must override this with their carrier algebra
        (see :func:`decompose_carrier_bands`).
        """
        if _contains_carrier(self):
            raise TypeError(
                f"{type(self).__name__} contains Carrier leaves but does not define "
                "carrier-band semantics; override bands() with this node's carrier algebra."
            )
        return (CarrierBand(envelope=self, freq=0.0),)


@dataclass(frozen=True)
class Constant(SignalNode):
    value: complex

    def evaluate(self, t: Any, *, xp: Any) -> Any:
        """Return the constant value, broadcast to the shape of *t*."""
        return xp.asarray(self.value, dtype=complex)

    def bands(self) -> tuple[CarrierBand, ...]:
        """Return the single zero-frequency band carrying this constant."""
        return (CarrierBand(envelope=self, freq=0.0),)


@dataclass(frozen=True)
class EnvelopeRef(SignalNode):
    """Reference to a pulse envelope evaluated at local time."""

    envelope: "Envelope"

    def evaluate(self, t: Any, *, xp: Any) -> Any:
        """Return the referenced envelope's complex ``value(t)``."""
        return self.envelope.sample(xp.asarray(t))

    def bands(self) -> tuple[CarrierBand, ...]:
        """Return the single zero-frequency band carrying this envelope."""
        return (CarrierBand(envelope=self, freq=0.0),)


@dataclass(frozen=True)
class CoefficientRef(SignalNode):
    """Internal signal leaf backed by a public component-owned coefficient."""

    coefficient: "TimeCoefficient"

    def evaluate(self, t: Any, *, xp: Any) -> Any:
        return xp.asarray(self.coefficient.value(t))


@dataclass(frozen=True)
class Window(SignalNode):
    """Gate *child* to ``[start, stop]``, with zero outside."""

    child: SignalNode
    start: float
    stop: float

    _signal_child_fields: ClassVar[tuple[str, ...]] = ("child",)

    def evaluate(self, t: Any, *, xp: Any) -> Any:
        """Return the child value inside ``[start, stop]`` (ns), zero elsewhere."""
        value = self.child.evaluate(t, xp=xp)
        t_arr = xp.asarray(t, dtype=float)
        mask = (t_arr >= self.start) & (t_arr <= self.stop)
        return xp.where(mask, value, xp.zeros_like(t_arr, dtype=complex))

    def bands(self) -> tuple[CarrierBand, ...]:
        """Return the child bands with the same time gate applied to each envelope."""
        return tuple(
            CarrierBand(Window(b.envelope, self.start, self.stop), b.freq)
            for b in self.child.bands()
        )


@dataclass(frozen=True)
class Shift(SignalNode):
    """Time-shift *child* by ``delta_t``: ``child(t - delta_t)``."""

    child: SignalNode
    delta_t: float

    _signal_child_fields: ClassVar[tuple[str, ...]] = ("child",)

    def evaluate(self, t: Any, *, xp: Any) -> Any:
        """Return the child evaluated at ``t - delta_t`` (ns)."""
        if isinstance(self.child, Window):
            # Compare on the caller's clock: (start + duration) - start
            # can round past duration and discard a closed window endpoint.
            window = self.child
            return Window(Shift(window.child, self.delta_t),
                          window.start + self.delta_t, window.stop + self.delta_t).evaluate(t, xp=xp)
        return self.child.evaluate(xp.asarray(t, dtype=float) - self.delta_t, xp=xp)

    def bands(self) -> tuple[CarrierBand, ...]:
        """Return the child bands, each carrying the shift's carrier phase.

        A time shift distributes over bands and contributes the constant
        carrier phase ``exp(-i·freq·Δt)`` per band.
        """
        return tuple(
            CarrierBand(
                Scale(Shift(b.envelope, self.delta_t), _shift_phase(b.freq, self.delta_t)),
                b.freq,
            )
            for b in self.child.bands()
        )


@dataclass(frozen=True)
class Scale(SignalNode):
    """Multiply *child* by a complex scalar ``factor``."""

    child: SignalNode
    factor: complex

    _signal_child_fields: ClassVar[tuple[str, ...]] = ("child",)

    def evaluate(self, t: Any, *, xp: Any) -> Any:
        """Return the child value scaled by ``factor``."""
        return xp.asarray(self.factor) * self.child.evaluate(t, xp=xp)

    def bands(self) -> tuple[CarrierBand, ...]:
        """Return the child bands with ``factor`` folded into each envelope."""
        return tuple(
            CarrierBand(Scale(b.envelope, self.factor), b.freq)
            for b in self.child.bands()
        )


@dataclass(frozen=True)
class PolarScale(SignalNode):
    """Scale *child* by ``amplitude * exp(i * theta)`` (both are pytree leaves)."""

    child: SignalNode
    amplitude: float
    theta: float

    _signal_child_fields: ClassVar[tuple[str, ...]] = ("child",)

    def evaluate(self, t: Any, *, xp: Any) -> Any:
        """Return the child value scaled by ``amplitude * exp(i * theta)``."""
        phase = _unit_phase(1j * self.theta) if is_jax_namespace(xp) else xp.exp(1j * self.theta)
        return self.amplitude * phase * self.child.evaluate(t, xp=xp)

    def bands(self) -> tuple[CarrierBand, ...]:
        """Return the child bands with the polar scale folded into each envelope."""
        return tuple(
            CarrierBand(PolarScale(b.envelope, self.amplitude, self.theta), b.freq)
            for b in self.child.bands()
        )


@dataclass(frozen=True)
class Add(SignalNode):
    children: tuple[SignalNode, ...]

    _signal_child_fields: ClassVar[tuple[str, ...]] = ("children",)

    def evaluate(self, t: Any, *, xp: Any) -> Any:
        """Return the sum of the children evaluated at *t* (ns)."""
        total = xp.asarray(0.0 + 0.0j, dtype=complex)
        for child in self.children:
            total = total + child.evaluate(t, xp=xp)
        return total

    def bands(self) -> tuple[CarrierBand, ...]:
        """Return the concatenation of every child's bands."""
        return tuple(b for child in self.children for b in child.bands())


@dataclass(frozen=True)
class Multiply(SignalNode):
    children: tuple[SignalNode, ...]

    _signal_child_fields: ClassVar[tuple[str, ...]] = ("children",)

    def evaluate(self, t: Any, *, xp: Any) -> Any:
        """Return the product of the children evaluated at *t* (ns)."""
        total = xp.asarray(1.0 + 0.0j, dtype=complex)
        for child in self.children:
            total = total * child.evaluate(t, xp=xp)
        return total

    def bands(self) -> tuple[CarrierBand, ...]:
        """Return the frequency convolution: the Cartesian product of child bands."""
        bands = [CarrierBand(Constant(1.0 + 0.0j), 0.0)]
        for child in self.children:
            child_bands = child.bands()
            bands = [
                CarrierBand(_mul_envelope(b.envelope, cb.envelope), b.freq + cb.freq)
                for b in bands
                for cb in child_bands
            ]
        return tuple(bands)


@dataclass(frozen=True)
class Conjugate(SignalNode):
    child: SignalNode

    _signal_child_fields: ClassVar[tuple[str, ...]] = ("child",)

    def evaluate(self, t: Any, *, xp: Any) -> Any:
        """Return the complex conjugate of the child evaluated at *t* (ns)."""
        return xp.conj(self.child.evaluate(t, xp=xp))

    def bands(self) -> tuple[CarrierBand, ...]:
        """Return the child bands with each envelope conjugated and its frequency negated."""
        return tuple(
            CarrierBand(Conjugate(b.envelope), -b.freq)
            for b in self.child.bands()
        )


@dataclass(frozen=True)
class RealPart(SignalNode):
    child: SignalNode

    _signal_child_fields: ClassVar[tuple[str, ...]] = ("child",)

    def evaluate(self, t: Any, *, xp: Any) -> Any:
        """Return the real part of the child evaluated at *t* (ns)."""
        return xp.real(self.child.evaluate(t, xp=xp))

    def bands(self) -> tuple[CarrierBand, ...]:
        """Return each band split into ``±freq`` halves with ``Re z = (z + z̄) / 2``."""
        bands: list[CarrierBand] = []
        for b in self.child.bands():
            bands.append(CarrierBand(Scale(b.envelope, 0.5), b.freq))
            bands.append(CarrierBand(Scale(Conjugate(b.envelope), 0.5), -b.freq))
        return tuple(bands)


@dataclass(frozen=True)
class ImagPart(SignalNode):
    """Imaginary quadrature of a complex analytic signal."""

    child: SignalNode

    _signal_child_fields: ClassVar[tuple[str, ...]] = ("child",)

    def evaluate(self, t: Any, *, xp: Any) -> Any:
        """Return the imaginary part of the child evaluated at *t* (ns)."""
        return xp.imag(self.child.evaluate(t, xp=xp))

    def bands(self) -> tuple[CarrierBand, ...]:
        """Split bands using ``Im z = (z - z_bar) / (2i)``."""
        bands: list[CarrierBand] = []
        for band in self.child.bands():
            bands.append(CarrierBand(Scale(band.envelope, -0.5j), band.freq))
            bands.append(
                CarrierBand(Scale(Conjugate(band.envelope), 0.5j), -band.freq)
            )
        return tuple(bands)


@dataclass(frozen=True)
class SignalPower(SignalNode):
    """Pointwise power of a scalar signal program."""

    child: SignalNode
    exponent: Any

    _signal_child_fields: ClassVar[tuple[str, ...]] = ("child",)

    def evaluate(self, t: Any, *, xp: Any) -> Any:
        return self.child.evaluate(t, xp=xp) ** self.exponent

    def bands(self) -> tuple[CarrierBand, ...]:
        exponent = maybe_concrete_scalar(self.exponent)
        if exponent is None or int(exponent) != exponent or exponent < 0:
            raise TypeError("Carrier-band expansion requires a non-negative integer signal power.")
        result: SignalProgram = Constant(1.0 + 0.0j)
        for _ in range(int(exponent)):
            result = Multiply((result, self.child))
        return result.bands()


@dataclass(frozen=True)
class Carrier(SignalNode):
    """Oscillating carrier ``exp(sign · i · freq · t)``.

    ``freq`` is in angular units (rad/ns). The default ``sign = -1`` matches
    the rotating-frame decomposition convention (Scully & Zubairy, *Quantum
    Optics*, §5). In this convention, a raising-type band on a ``+Δ`` detuning
    rotates as ``exp(−iΔt)``. Both fields are registered as pytree children.
    ``freq`` can be traced, but ``sign`` is semantically a static ``±1``, so do
    not map over it.

    Attributes
    ----------
    freq : scalar
        Angular carrier frequency in rad/ns.
    sign : {-1, 1}
        Sign in the complex exponential.
    """

    freq: float
    sign: Literal[-1, 1] = -1

    def evaluate(self, t: Any, *, xp: Any) -> Any:
        """Return ``exp(sign · i · freq · t)``.

        Parameters
        ----------
        t : scalar or array_like
            Evaluation times in ns.
        xp : module
            NumPy-like array namespace.
        """
        phase = 1j * self.sign * self.freq * xp.asarray(t, dtype=float)
        return _unit_phase(phase) if is_jax_namespace(xp) else xp.exp(phase)

    def bands(self) -> tuple[CarrierBand, ...]:
        """Return the single ``sign·freq`` band with a unit-constant envelope."""
        return (CarrierBand(envelope=Constant(1.0 + 0.0j), freq=self.sign * self.freq),)


SignalProgram: TypeAlias = SignalNode


@jax.custom_jvp
def _imaginary_exp(z: Any) -> Any:
    """Return ``exp(z)`` for ``Re z = ±0`` from a cosine and a sine, with the bits of XLA's guarded exponential.

    With ``exp(±0) = 1``, the guard for a zero ``Im z`` moves to the angle. The derivative is the one of ``exp``,
    and one compiled program gives eager calls the bits of traced ones.
    """
    angle = jnp.where(jnp.imag(z) == 0, 0.0, jnp.imag(z))
    return jax.lax.complex(jnp.cos(angle), jnp.sin(angle))


_imaginary_exp.defjvp(lambda primals, tangents: (_imaginary_exp(*primals), tangents[0] * _imaginary_exp(*primals)))
_unit_phase = jax.jit(_imaginary_exp)


def _contains_carrier(node: SignalNode) -> bool:
    """True when the subtree rooted at *node* contains a :class:`Carrier` leaf."""
    if isinstance(node, Carrier):
        return True
    return any(_contains_carrier(child) for child in node.signal_children())


@dataclass(frozen=True)
class ScalarModulation:
    """Mark a :data:`SignalProgram` as a scalar modulation.

    Attributes
    ----------
    signal : SignalProgram
        Backend-neutral scalar time dependence.
    """

    signal: SignalProgram

    def __post_init__(self) -> None:
        # Reconstruct registered envelopes/coefficients as well as signal nodes.
        object.__setattr__(self, "signal", jtu.tree_map(capture_solve_input, self.signal))


jtu.register_pytree_node(
    ScalarModulation,
    lambda obj: ((obj.signal,), ()),
    lambda _aux, children: ScalarModulation(signal=children[0]),
)


def signal_children(node: Any) -> tuple:
    """Return the :data:`SignalProgram` child nodes of *node*.

    Dispatches to :meth:`SignalNode.signal_children`. A
    :class:`ScalarModulation` wrapper contributes its ``signal``.
    :attr:`EnvelopeRef.envelope` is an ``Envelope``, not a ``SignalProgram``
    child, and so is *not* returned here.
    """
    if isinstance(node, ScalarModulation):
        return (node.signal,)
    if isinstance(node, SignalNode):
        return node.signal_children()
    return ()


def signal_window_bounds(signal: Any, shift: Any = 0.0) -> list[tuple[Any, Any]]:
    """Return absolute window edges, and keep native values and batch axes.

    Enclosing shifts move every descendant window's clock. Collecting the
    structure makes no numerical decisions, so timing stays differentiable.
    """
    if isinstance(signal, Shift):
        return signal_window_bounds(signal.child, shift + signal.delta_t)
    bounds = [(signal.start + shift, signal.stop + shift)] if isinstance(signal, Window) else []
    for child in signal_children(signal):
        bounds.extend(signal_window_bounds(child, shift))
    return bounds


def evaluate_signal_program(signal: SignalProgram, t: Any, *, xp: Any | None = None) -> Any:
    """Evaluate a signal program at time(s) *t* (ns), with *xp* defaulting to NumPy."""
    if not isinstance(signal, SignalNode):
        raise TypeError(f"Unsupported signal program node {type(signal).__name__}")
    xp = np if xp is None else xp
    return signal.evaluate(t, xp=xp)


# ── Signal Simplification ─────────────────────────────────────────


def simplify_signal(signal: SignalProgram) -> SignalProgram:
    """Recursively simplify a signal program by canceling exact opposing carrier pairs."""
    signal = signal.rebuild_children(simplify_signal)
    replacement = _cancel_opposing_carriers(signal)
    if replacement is not None:
        signal = replacement
    return signal


def _freq_key(freq: Any) -> Any:
    """Return a hashable key for a carrier frequency that is safe under JAX tracing.

    Concrete scalars hash directly and participate in the carrier
    cancellation rewrite. JAX tracers are unhashable, so the key falls
    back to ``id(freq)``, which is deliberately conservative: two distinct tracer
    objects carrying the same traced value will not be merged (and so
    their carriers will not cancel), but no incorrect cancellation is
    ever introduced. The traced value itself is never branched on.
    """
    try:
        hash(freq)
        return freq
    except TypeError:
        return id(freq)


def _cancel_opposing_carriers(signal: SignalProgram) -> SignalProgram | None:
    """Cancel exact opposing ``Carrier`` pairs (``+freq`` / ``-freq``) inside a :class:`Multiply`."""
    if not isinstance(signal, Multiply):
        return None

    kept: list[SignalProgram] = []
    # (freq_key, sign) -> count of unmatched carriers
    carriers: dict[tuple[Any, int], int] = {}
    # Parallel map from freq_key back to actual freq value (for reconstruction)
    freq_for_key: dict[Any, Any] = {}
    for child in signal.children:
        if isinstance(child, Carrier):
            fk = _freq_key(child.freq)
            freq_for_key[fk] = child.freq
            key = (fk, child.sign)
            opposite = (fk, -child.sign)
            if carriers.get(opposite, 0):
                carriers[opposite] -= 1
                continue
            carriers[key] = carriers.get(key, 0) + 1
            continue
        kept.append(child)

    for (fk, sign), count in carriers.items():
        # `sign` is always -1 or 1 at runtime (negation of a Literal[-1, 1] widens to
        # int under mypy's numeric-literal rules); this is a pure typing gap.
        kept.extend(Carrier(freq=freq_for_key[fk], sign=cast(Literal[-1, 1], sign)) for _ in range(count))
    kept = [child for child in kept if child != Constant(1.0 + 0.0j)]
    if not kept:
        return Constant(1.0 + 0.0j)
    if len(kept) == 1:
        return kept[0]
    return Multiply(tuple(kept))


# ── Carrier-Band Normalization ────────────────────────────────────


@dataclass(frozen=True)
class CarrierBand:
    """One band of a carrier-normalized signal: ``envelope(t) · exp(i · freq · t)``.

    :func:`decompose_carrier_bands` rewrites any :data:`SignalProgram` into a
    sum of these bands. Each ``envelope`` is carrier-free (no :class:`Carrier`
    leaves) and therefore slow. ``freq`` is the angular band frequency (rad/ns,
    sign folded in, JAX-traceable). Backends use this to keep the fast
    oscillation analytic and sample only the slow envelope. Unlike pre-sampling
    the whole product, this is exact for every carrier, resonant or not.
    """

    envelope: SignalProgram
    freq: Any


def _shift_phase(freq: Any, delta_t: float) -> Any:
    """Constant carrier phase ``exp(-i · freq · delta_t)`` from a time shift.

    Stays JAX-traceable when either the band frequency or the time shift is
    traced. NumPy is used only when both operands are concrete.
    """
    concrete_freq = maybe_concrete_scalar(freq)
    concrete_time = maybe_concrete_scalar(delta_t)
    if concrete_freq is not None and concrete_time is not None:
        return complex(np.exp(-1j * concrete_freq * concrete_time))
    return _unit_phase(-1j * freq * delta_t)


def _mul_envelope(a: SignalProgram, b: SignalProgram) -> SignalProgram:
    """Multiply two carrier-free envelopes, folding the trivial ``Constant(1)`` identity.

    The ``== unit`` comparisons are structural dataclass equality, not a
    branch on a traced value: the only ``Constant`` that appears here is
    the literal ``Constant(1.0 + 0.0j)`` Multiply seed (concrete), and any
    traced envelope node is a different type, so ``==`` short-circuits on
    the type mismatch without touching a tracer.
    """
    unit = Constant(1.0 + 0.0j)
    if a == unit:
        return b
    if b == unit:
        return a
    return Multiply((a, b))


def decompose_carrier_bands(signal: SignalProgram) -> tuple[CarrierBand, ...]:
    """Rewrite *signal* into ``Σ_k envelope_k(t) · exp(i · freq_k · t)`` with carrier-free envelopes.

    It is the scalar-coefficient analogue of the operator band decomposition in
    :mod:`quchip.engine.bands`. Every :class:`Carrier` leaf is pulled out into
    a band frequency, leaving a slow, carrier-free ``envelope`` for each band.
    The rewrite is exact and follows the carrier algebra, implemented
    node-locally in each :meth:`SignalNode.bands`:

    * ``Carrier(freq, sign)`` → one band ``(1, sign·freq)``.
    * ``Conjugate`` → conjugate the envelope, flip the band frequency.
    * ``RealPart`` → split each band into ``±freq`` (``Re z = (z+z̄)/2``).
    * ``Multiply`` → frequency convolution (Cartesian product of bands).
    * ``Add`` → concatenate bands.
    * ``Scale`` / ``PolarScale`` / ``Window`` / ``Shift`` → distribute over
      bands (``Shift`` also contributes the constant phase ``exp(-i·freq·Δt)``).

    All frequency arithmetic stays in JAX-traceable terms (no ``float()``,
    no branching on traced values).
    """
    if not isinstance(signal, SignalNode):
        raise TypeError(f"Unsupported signal program node {type(signal).__name__}")
    return signal.bands()
