"""IR types shared by engine responsibilities and backends.

This module sets the conventions between the engine and its backends. It
defines two families of immutable, JAX-pytree-friendly types:

1. Resolved open-system physics: :class:`ResolvedSLH`, the Hamiltonian terms,
   and :class:`EngineResult` with the solve-applied terms and its
   :class:`ResolvedFrame`. Operators are stored as
   :class:`~quchip.algebra.canonical.CanonicalOperator`, which backends
   convert to and from their own format.

2. Solve requests: :class:`SolveProblem` and :class:`SolveBatch`, the frozen
   hand-offs to backends. The chip owns the ``backend`` selection. Do not put
   ``backend`` in ``options``.

The signal programs are in :mod:`quchip.declarative.signals` and the control
operations in :mod:`quchip.control.ops`. Their old paths in this module warn
with a ``DeprecationWarning``, and quchip 0.7.0 removes them.

A note on 2π: engine assembly scales every operator here by 2π. Carrier
frequencies are stored in angular units (rad/ns). IR consumers (backends,
analyses) must not re-apply 2π.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field, replace
from types import ModuleType
from typing import TYPE_CHECKING, Any, Literal, TypeAlias

import jax.tree_util as jtu
import numpy as np

from quchip.algebra.canonical import CanonicalOperator
from quchip.declarative.signals import ScalarModulation as _ScalarModulation
from quchip.engine.reference import FieldChannel, ReferencePlane
from quchip.utils.deprecation import warn_renamed
from quchip.utils.jax_utils import (
    array_namespace,
    contains_tracer,
    is_jax_namespace,
    maybe_concrete_scalar,
    select_array_module,
)
from quchip.utils.constants import TWO_PI
from quchip.utils.values import capture_solve_input

if TYPE_CHECKING:
    from quchip.engine.dressing import BareProductReference
    from quchip.control.signal import SignalKey
    from quchip.engine.frames import FramePlan
    from quchip.declarative.expr import PhysicsExpr
    from quchip.devices.base import BaseDevice
    # The names that moved out of this module, for type checkers.
    from quchip.control.ops import CoherentOp, ControlOp, DriveOp
    from quchip.declarative.signals import (
        Add,
        Carrier,
        CarrierBand,
        CoefficientRef,
        Conjugate,
        Constant,
        EnvelopeRef,
        ImagPart,
        Multiply,
        PolarScale,
        RealPart,
        ScalarModulation,
        Scale,
        Shift,
        SignalNode,
        SignalPower,
        SignalProgram,
        Window,
        decompose_carrier_bands,
        evaluate_signal_program,
        signal_children,
        signal_window_bounds,
        simplify_signal,
    )

__all__ = [
    "Add",
    "BoundCoherentInput",
    "CanonicalOperator",
    "Carrier",
    "CarrierBand",
    "ChannelAccess",
    "CoefficientRef",
    "CoherenceResponseProblem",
    "CoherentOp",
    "CollapseTerm",
    "Conjugate",
    "Constant",
    "ControlOp",
    "DriveOp",
    "DroppedTerm",
    "DynamicTerm",
    "EngineResult",
    "EnvelopeRef",
    "HamiltonianProgram",
    "HamiltonianTemplate",
    "ImagPart",
    "LinearResponseProblem",
    "Multiply",
    "PolarScale",
    "RealPart",
    "ResolvedFrame",
    "ResolvedSLH",
    "SLHChannel",
    "ScalarLike",
    "ScalarModulation",
    "Scale",
    "Shift",
    "SignalNode",
    "SignalPower",
    "SignalProgram",
    "SolveBatch",
    "SolveProblem",
    "StateStorage",
    "StaticTerm",
    "SteadyStateProblem",
    "TermOrigin",
    "Window",
    "aggregate_batch_metadata",
    "decompose_carrier_bands",
    "evaluate_signal_program",
    "signal_children",
    "signal_window_bounds",
    "simplify_signal",
]


def _as_time_coefficient(value: Any, *, owner: str) -> ScalarModulation:
    """Convert a public component-owned coefficient to the private engine wrapper."""
    from quchip.declarative.dynamics import TimeCoefficient

    if not isinstance(value, TimeCoefficient):
        raise TypeError(
            f"{owner} coefficient must be a TimeCoefficient; got {type(value).__name__}."
        )
    return _ScalarModulation(signal=value._signal_program())


# ── Canonical Operator ──────────────────────────────────────────────

# ── Hamiltonian Terms ───────────────────────────────────────────────

TermOrigin: TypeAlias = Literal[
    "device", "coupling", "drive", "crosstalk", "flux", "port", "network"
]


@dataclass(frozen=True)
class StaticTerm:
    """Time-independent Hamiltonian contribution.

    Engine assembly scales ``operator`` by 2π, so backends must not
    re-apply it. ``coefficient`` multiplies ``operator`` and can be a concrete
    scalar or a JAX tracer (for example, sweeps over static couplings or
    detunings). ``origin`` is purely advisory metadata.

    Attributes
    ----------
    operator : CanonicalOperator
        Operator in angular-frequency units.
    coefficient : scalar
        Scalar multiplier, default one.
    origin : str
        Component category that defined the term.
    metadata : dict
        Advisory term metadata.
    """

    operator: CanonicalOperator
    coefficient: complex = 1.0
    origin: TermOrigin = "device"
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class DynamicTerm:
    """Time-dependent Hamiltonian contribution ``operator · f(t)``.

    ``f(t)`` is wrapped in :class:`ScalarModulation`, which each backend converts
    into its native coefficient representation (for example, a QuTiP callback
    or a dynamiqs sampled array). The ``operator`` is 2π-scaled already (see
    module docstring). ``tag`` is an optional human label that does not
    participate in physics.

    Attributes
    ----------
    operator : CanonicalOperator
        Operator in angular-frequency units.
    time_dependence : ScalarModulation
        Scalar coefficient evaluated in time.
    origin : str
        Component category that defined the term.
    tag : str or None
        Optional diagnostic label.
    """

    operator: CanonicalOperator
    time_dependence: ScalarModulation
    origin: TermOrigin = "drive"
    tag: str | None = None


@dataclass(frozen=True)
class CollapseTerm:
    """Backend-neutral Lindblad channel, optionally exposed as a port.

    Attributes
    ----------
    operator : CanonicalOperator
        Dimensionless local jump operator before rate scaling.
    rate : scalar
        Lindblad rate in ``1/ns``.
    source, channel : str
        Owning component and local channel labels.
    parameter_paths : tuple of str
        Parameter paths controlling the channel.
    phase : scalar or None
        Coupling phase in radians.
    frame_frequency : scalar or None
        Accessible-channel carrier in GHz, and ``None`` marks a hidden channel.
    """

    operator: CanonicalOperator
    rate: Any
    source: str
    channel: str
    parameter_paths: tuple[str, ...] = ()
    phase: Any = None
    frame_frequency: Any = None

    @property
    def label(self) -> str:
        """Return the input-output label for an accessible channel."""
        return self.source

    def latex(self) -> str:
        """Render this collapse channel as an opaque named operator."""
        symbols = {
            "T1": "T_1",
            "T2": "T_2",
            "thermal_occupation": r"\bar n",
            "internal_quality_factor": "Q_\\mathrm{int}",
            "external_quality_factor": "Q_\\mathrm{ext}",
        }
        rendered: list[str] = []
        for path in self.parameter_paths:
            scope, name = path.rsplit(".", 1)
            symbol = symbols.get(name, name)
            if "_" in symbol and not symbol.startswith("\\"):
                base, subscript = symbol.split("_", 1)
                rendered.append(rf"{base}_{{{subscript},{scope}}}")
            else:
                rendered.append(rf"{symbol}_{{{scope}}}")
        arguments = ", ".join(rendered)
        suffix = rf"\!\left({arguments}\right)" if arguments else ""
        return rf"\hat L_{{{self.source},{self.channel}}}{suffix}"


ChannelAccess: TypeAlias = Literal["exposed", "hidden"]


@dataclass(frozen=True)
class HamiltonianProgram:
    """Resolved static and time-dependent Hamiltonian contributions.

    Attributes
    ----------
    static_terms : tuple of StaticTerm
        Time-independent contributions.
    dynamic_terms : tuple of DynamicTerm
        Time-dependent contributions.
    """

    static_terms: tuple[StaticTerm, ...] = ()
    dynamic_terms: tuple[DynamicTerm, ...] = ()


@dataclass(frozen=True)
class SLHChannel:
    """One resolved Markov channel and its boundary accessibility.

    Attributes
    ----------
    key : str
        Unique resolved channel key.
    accessibility : {"exposed", "hidden"}
        If the channel reaches the modeled experiment boundary.
    collapse : CollapseTerm
        Channel record that the component defines.
    coupling_operator : CanonicalOperator or None
        Resolved physical coupling operator, when already composed.
    reference : ReferencePlane
        External reference-plane transfer.
    input_occupation : scalar or None
        Markov input occupation for a thermal field.
    """

    key: str
    accessibility: ChannelAccess
    collapse: CollapseTerm
    coupling_operator: CanonicalOperator | None = None
    reference: ReferencePlane = field(default_factory=ReferencePlane)
    input_occupation: Any = None

    @property
    def carrier(self) -> Any:
        """Return this channel's stationary carrier in GHz, zero when unframed."""
        return 0.0 if self.collapse.frame_frequency is None else self.collapse.frame_frequency

    @property
    def coupling(self) -> CanonicalOperator:
        """Return the physical coupling operator for this channel."""
        if self.coupling_operator is not None:
            return self.coupling_operator
        phase = 0.0 if self.collapse.phase is None else self.collapse.phase
        prefer_jax = contains_tracer((self.collapse.rate, phase)) or any(
            is_jax_namespace(array_namespace(value))
            for value in (self.collapse.rate, phase)
        )
        xp = select_array_module(prefer_jax)
        return self.collapse.operator.scaled(
            xp.exp(1j * xp.asarray(phase)) * xp.sqrt(xp.asarray(self.collapse.rate)),
            tag=f"slh:{self.key}",
        )

    @property
    def collapse_term(self) -> CollapseTerm:
        """Return the solver-facing collapse record for this resolved channel."""
        if self.coupling_operator is None:
            return self.collapse
        return replace(
            self.collapse,
            operator=self.coupling_operator,
            rate=1.0,
            source=self.key,
            channel="resolved_slh",
            phase=None,
        )


@dataclass(frozen=True)
class ResolvedSLH:
    """Immutable, input-free normal form for resolved Markovian physics.

    Attributes
    ----------
    scattering : array_like
        Unitary scalar channel matrix ``S``.
    hamiltonian : HamiltonianProgram
        Resolved Hamiltonian ``H``.
    channels : tuple of SLHChannel
        Coupling channels ``L`` in scattering order.
    support : array_like or None
        Boolean structural reachability matrix.
    output_network : object or None
        Captured external output processing.

    Notes
    -----
    See :doc:`/physics` for the SLH composition and channel conventions.
    """

    scattering: Any
    hamiltonian: HamiltonianProgram
    channels: tuple[SLHChannel, ...] = ()
    support: Any = None
    output_network: Any = None

    @property
    def has_network_hamiltonian(self) -> bool:
        """Return if connection resolution generated coherent Hamiltonian terms."""
        return any(term.origin == "network" for term in self.hamiltonian.static_terms)

    def __post_init__(self) -> None:
        size = len(self.channels)
        support = (
            np.ones((size, size), dtype=bool)
            if self.support is None
            else np.array(self.support, dtype=bool, copy=True)
        )
        if support.shape != (size, size):
            raise ValueError(
                f"ResolvedSLH support must be one boolean per channel pair; got {support.shape} for {size} channels."
            )
        support.setflags(write=False)
        object.__setattr__(self, "support", support)
        scattering = self.scattering
        if isinstance(scattering, np.ndarray) or not hasattr(scattering, "shape"):
            scattering = np.array(scattering, dtype=complex, copy=True)
            scattering.setflags(write=False)
            object.__setattr__(self, "scattering", scattering)
        shape = tuple(scattering.shape)
        expected_shape = (len(self.channels), len(self.channels))
        if shape != expected_shape:
            raise ValueError(
                "ResolvedSLH scattering must have one row and column per channel; "
                f"got {shape} for {len(self.channels)} channels."
            )

        keys = tuple(channel.key for channel in self.channels)
        if len(set(keys)) != len(keys):
            raise ValueError("ResolvedSLH channel keys must be unique.")

        seen_hidden = False
        for channel in self.channels:
            if channel.accessibility == "hidden":
                seen_hidden = True
            elif channel.accessibility == "exposed" and seen_hidden:
                raise ValueError("ResolvedSLH exposed channels must appear before hidden channels.")

        if not contains_tracer(scattering):
            concrete = np.asarray(scattering, dtype=complex)
            identity = np.eye(len(self.channels), dtype=complex)
            if not np.allclose(concrete.conj().T @ concrete, identity, rtol=1e-10, atol=1e-12):
                raise ValueError("ResolvedSLH concrete scattering must be unitary.")

    @classmethod
    def from_terms(
        cls,
        *,
        static_terms: tuple[StaticTerm, ...],
        dynamic_terms: tuple[DynamicTerm, ...],
        collapse_terms: tuple[CollapseTerm, ...],
    ) -> "ResolvedSLH":
        """Build an identity-scattering model from engine terms.

        Parameters
        ----------
        static_terms : tuple of StaticTerm
            Static Hamiltonian contributions.
        dynamic_terms : tuple of DynamicTerm
            Dynamic Hamiltonian contributions.
        collapse_terms : tuple of CollapseTerm
            Lindblad channels that the components define.
        """
        exposed: list[SLHChannel] = []
        hidden: list[SLHChannel] = []
        key_counts: dict[str, int] = {}
        for collapse in collapse_terms:
            accessibility: ChannelAccess = (
                "exposed" if collapse.frame_frequency is not None else "hidden"
            )
            prefix = "external" if accessibility == "exposed" else "hidden"
            base_key = f"{prefix}.{collapse.source}.{collapse.channel}"
            occurrence = key_counts.get(base_key, 0) + 1
            key_counts[base_key] = occurrence
            channel = SLHChannel(
                key=base_key if occurrence == 1 else f"{base_key}#{occurrence}",
                accessibility=accessibility,
                collapse=collapse,
            )
            (exposed if accessibility == "exposed" else hidden).append(channel)
        channels = tuple((*exposed, *hidden))
        return cls(
            scattering=np.eye(len(channels), dtype=complex),
            hamiltonian=HamiltonianProgram(
                static_terms=tuple(static_terms),
                dynamic_terms=tuple(dynamic_terms),
            ),
            channels=channels,
            support=np.eye(len(channels), dtype=bool),
        )

    @property
    def S(self) -> Any:
        """Return the scalar scattering matrix."""
        return self.scattering

    def feeds(self, output_index: int, input_index: int) -> bool:
        """Return if one input structurally reaches one output.

        Parameters
        ----------
        output_index, input_index : int
            Output row and input column in channel order.
        """
        return bool(self.support[output_index, input_index])

    @property
    def L(self) -> tuple[CanonicalOperator, ...]:
        """Return physical coupling operators in channel order."""
        return tuple(channel.coupling for channel in self.channels)

    @property
    def H(self) -> HamiltonianProgram:
        """Return the resolved Hamiltonian program."""
        return self.hamiltonian

    @property
    def external_channels(self) -> tuple[SLHChannel, ...]:
        """Return the exposed boundary channels."""
        return tuple(channel for channel in self.channels if channel.accessibility == "exposed")

    @property
    def hidden_channels(self) -> tuple[SLHChannel, ...]:
        """Return channels traced out by the modeled experiment."""
        return tuple(channel for channel in self.channels if channel.accessibility == "hidden")

    @property
    def collapse_terms(self) -> tuple[CollapseTerm, ...]:
        """Return solver-facing collapse records in resolved channel order."""
        terms = [channel.collapse_term for channel in self.channels]
        thermal = [(index, channel) for index, channel in enumerate(self.channels)
                   if channel.input_occupation is not None]
        if not thermal:
            return tuple(terms)
        xp = select_array_module(contains_tracer((self.S, *(c.input_occupation for _, c in thermal),
                                                  *(operator.values for operator in self.L))))
        operators = xp.stack([xp.asarray(operator.to_dense()) for operator in self.L])
        for index, channel in thermal:
            # Input j couples through K_j = (S† L)_j, not the output row L_j.
            values = xp.einsum("i,ijk->jk", xp.conj(xp.asarray(self.S)[:, index]), operators)
            for name, matrix in (("emission", values), ("absorption", xp.conj(values.T))):
                template = channel.coupling
                operator = CanonicalOperator.from_dense(
                    matrix, dims=template.dims, basis=template.basis,
                    subsystem_labels=template.subsystem_labels, tag=f"thermal:{channel.key}:{name}",
                )
                terms.append(CollapseTerm(operator=operator, rate=channel.input_occupation,
                                          source=channel.key, channel=f"thermal_{name}"))
        return tuple(terms)

@dataclass(frozen=True)
class DroppedTerm:
    """Advisory record for a Hamiltonian term elided by an approximation.

    For static interactions, ``amplitude`` and ``frequency`` identify the
    entry with the largest ``|V|²/|E_col - E_row|`` in isolated energy
    coordinates. This perturbative scale is a heuristic, not an error bound.
    A nonzero entry at zero detuning is resonant. Its scale is infinite.
    A zero amplitude contributes no shift. Numeric fields use ordinary GHz
    and can be traced. The selected entry can change as parameters vary.

    Parameters
    ----------
    source : str
        Label of the owning component (coupling / drive / …) that
        dropped the term.
    operator : str
        Human-readable operator string (for example ``"a_q0 · a_q1"``).
    reason : str
        Short reason (for example ``"discarded by RWA band selection"``).
    band_weights : tuple[int, ...] | None
        Energy-index weights ``column - row``, one per supported device in
        the order that the owner defines (for example ``(1, 1)`` for ``a·b``).
        Lowering has positive weight, opposite to the level change.
        ``None`` when not applicable.
    amplitude : Any | None
        Magnitude of the selected static matrix element in GHz, possibly
        traced. ``None`` for time-dependent terms or unknown amplitudes.
    frequency : Any | None
        Absolute bare-energy detuning of that same entry in GHz, independent
        of the frame and possibly traced. Zero denotes resonance.
        ``None`` when unknown, including general time-dependent terms.
    frame_frequency : Any | None
        Absolute frame carrier in GHz, possibly traced. For a scheduled
        drive this includes its dropped signal partner. ``None`` when unknown.
        This carrier is not a physical transition detuning.
    """
    source: str
    operator: str
    reason: str
    band_weights: tuple[int, ...] | None = None
    amplitude: Any = None
    frequency: Any = None
    frame_frequency: Any = None


@dataclass(frozen=True)
class BoundCoherentInput:
    """One solve-bound incident field, kept outside input-free SLH.

    ``reference_beta`` is the signal scheduled at the external reference plane
    as defined. ``beta`` is shifted by the total duration of the exposure's
    inbound reference run and is the field composed with the Markov boundary.
    """

    exposure: str
    source_label: str
    beta: SignalProgram
    reference_beta: SignalProgram

    def __post_init__(self) -> None:
        for name in ("beta", "reference_beta"):
            object.__setattr__(self, name, jtu.tree_map(capture_solve_input, getattr(self, name)))


@dataclass(frozen=True)
class _ResolvedDressingContext:
    """Frozen basis/backend data needed to analyze one resolved snapshot.

    This is deliberately private engine metadata: backends still consume the
    canonical operators in :class:`EngineResult`, while ``dress()`` uses the
    backend that created the snapshot to preserve native eigenstate objects.
    Local reference factors come from captured basis resolution, so later
    mutation of the source chip cannot change their meaning.
    """

    backend: Any = field(repr=False, compare=False)
    reference: BareProductReference = field(repr=False, compare=False)
    # Backend argument of the chip of a model that the array kernel built, or None for a chip with no
    # backend. Such a model serves every backend, so ``dress()`` selects the backend of the call from it.
    chip_backend: Any = field(default=None, repr=False, compare=False)


@dataclass(frozen=True)
class EngineResult:
    """Backend-neutral resolved physics passed to backends.

    Represents

    .. math::
        H(t) \\;=\\; \\sum_s c_s \\, O_s
                   \\;+\\; \\sum_d O_d \\, f_d(t)

    ``slh`` is the input-free Markov model. ``applied_hamiltonian`` holds
    scheduled controls and solve-bound coherent drives. Operators already
    include the 2π conversion. Backends can use ``metadata`` integration hints
    but remain responsible for resolving finite-support dynamics.
    ``dropped_terms`` is advisory approximation metadata.

    Attributes
    ----------
    slh : ResolvedSLH
        Input-free resolved scattering, Hamiltonian, and channel description.
    applied_hamiltonian : HamiltonianProgram
        Solve-bound static and dynamic terms added after the input-free model.
    coherent_inputs : tuple
        Captured coherent source bindings used to assemble those terms.
    dims : tuple of int
        Solver dimensions. A compact solve uses one coordinate axis. Physical
        dimensions remain in excitation_space and in the public result.
    excitation_space : object or None
        Captured exact excitation coordinate map. None denotes product coordinates.
    metadata : dict
        Advisory solver hints, with frequencies in GHz and time scales in ns.
    dropped_terms : tuple of DroppedTerm
        Terms removed by the selected approximation, kept for diagnostics.
    bases : mapping
        Per-device records of the map from the device's own basis to the solver basis.
    authored : object or None
        Captured description of the physics as defined.
    resolved_frame : ResolvedFrame
        Frame frequencies and demodulation convention used by assembly.
    approximation : Approximation or None
        Approximation captured by this resolved snapshot.
    dynamical_supports : tuple of tuple of str
        Device groups coupled by kept dynamical terms.
    dissipation : bool
        If :attr:`collapse_terms` exposes the resolved dissipators.
    """

    slh: ResolvedSLH
    applied_hamiltonian: HamiltonianProgram = field(default_factory=HamiltonianProgram)
    coherent_inputs: tuple[BoundCoherentInput, ...] = ()
    dims: tuple[int, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)
    dropped_terms: tuple[DroppedTerm, ...] = ()
    bases: Mapping[str, Any] = field(default_factory=dict)
    authored: Any = None
    resolved_frame: Any = None
    approximation: Any = None
    dynamical_supports: tuple[tuple[str, ...], ...] = ()
    dissipation: bool = True
    excitation_space: Any = field(default=None, repr=False, compare=False)
    _dressing_context: _ResolvedDressingContext | None = field(
        default=None,
        repr=False,
        compare=False,
    )

    @property
    def static_terms(self) -> tuple[StaticTerm, ...]:
        """Return resolved and solve-applied static Hamiltonian terms."""
        return self.slh.H.static_terms + self.applied_hamiltonian.static_terms

    @property
    def _static_term_ids(self) -> tuple[int, ...]:
        """Identify retained terms, never the temporary aggregate tuple."""
        return tuple(id(term) for term in self.static_terms)

    @property
    def dynamic_terms(self) -> tuple[DynamicTerm, ...]:
        """Return resolved and solve-applied time-dependent Hamiltonian terms."""
        return self.slh.H.dynamic_terms + self.applied_hamiltonian.dynamic_terms

    @property
    def collapse_terms(self) -> tuple[CollapseTerm, ...]:
        """Return active collapse records in SLH channel order."""
        if not self.dissipation:
            return ()
        return self.slh.collapse_terms

    def dress(
        self,
        *,
        at_time: Any | None = None,
        overlap_threshold: float = 0.5,
        labeling: str = "DE",
    ) -> Any:
        """Dress this resolved Hamiltonian, optionally at one instant.

        Unlike :meth:`Chip.dress <quchip.Chip.dress>`, this method analyzes the
        selected frame and approximation stored in this snapshot. A snapshot
        with dynamic Hamiltonian terms requires ``at_time``. The result is an
        instantaneous eigensystem, not a Floquet analysis. A compact pulse
        snapshot analyzes only its retained invariant space. Its eigenstates
        use those compact solver coordinates.

        Parameters
        ----------
        at_time : scalar or None, optional
            Instant in ns for dynamic snapshots.
        overlap_threshold : float, default=0.5
            Minimum bare-state overlap accepted for labeling.
        labeling : str, default="DE"
            Bare-to-dressed assignment strategy.
        """
        from quchip.engine.dressing import dress_engine_result

        return dress_engine_result(
            self,
            at_time=at_time,
            overlap_threshold=overlap_threshold,
            labeling=labeling,
        )

    def with_applied_hamiltonian_terms(
        self,
        *,
        static_terms: tuple[StaticTerm, ...] | None = None,
        dynamic_terms: tuple[DynamicTerm, ...] | None = None,
    ) -> "EngineResult":
        """Return a copy with solve-bound Hamiltonian terms replaced.

        Parameters
        ----------
        static_terms : tuple of StaticTerm or None, optional
            Replacement static terms. ``None`` keeps them.
        dynamic_terms : tuple of DynamicTerm or None, optional
            Replacement dynamic terms. ``None`` keeps them.
        """
        applied = replace(
            self.applied_hamiltonian,
            static_terms=(
                self.applied_hamiltonian.static_terms
                if static_terms is None
                else tuple(static_terms)
            ),
            dynamic_terms=(
                self.applied_hamiltonian.dynamic_terms
                if dynamic_terms is None
                else tuple(dynamic_terms)
            ),
        )
        return replace(self, applied_hamiltonian=applied)

    def _contains_tracer(self) -> bool:
        """Return whether any value-bearing field belongs to a JAX trace.

        Engine IR containers are frozen records rather than JAX pytrees, so
        cache guards must inspect their array-bearing fields explicitly.
        """
        operators = (
            tuple(term.operator for term in self.static_terms)
            + tuple(term.operator for term in self.dynamic_terms)
            + tuple(term.operator for term in self.collapse_terms)
        )
        operator_payloads = tuple(
            (
                operator.values,
                operator.indices,
                operator.indptr,
                operator.offsets,
            )
            for operator in operators
        )
        basis_payloads = tuple(
            (record.vectors, record.energies, record.energy_vectors,
             record.authored_hamiltonian.numeric_values()
             if hasattr(record.authored_hamiltonian, "numeric_values") else record.authored_hamiltonian)
            for record in self.bases.values()
        )
        authored_values = (
            self.authored.numeric_values()
            if hasattr(self.authored, "numeric_values")
            else self.authored
        )
        return contains_tracer(
            (
                operator_payloads,
                tuple(term.coefficient for term in self.static_terms),
                tuple(term.time_dependence for term in self.dynamic_terms),
                tuple(
                    (term.rate, term.phase, term.frame_frequency)
                    for term in self.collapse_terms
                ),
                tuple(
                    (term.amplitude, term.frequency, term.frame_frequency)
                    for term in self.dropped_terms
                ),
                tuple(
                    (item.beta, item.reference_beta)
                    for item in self.coherent_inputs
                ),
                basis_payloads,
                authored_values,
                self.resolved_frame,
                self.metadata,
            )
        )

    @property
    def port_terms(self) -> tuple[CollapseTerm, ...]:
        """Return active collapse channels that cross an accessible port boundary."""
        if not self.dissipation:
            return ()
        return tuple(channel.collapse_term for channel in self.slh.external_channels)

    def hamiltonian(self) -> PhysicsExpr:
        """Return the exact canonical Hamiltonian as an inspectable expression.

        This expression derives from the same terms backends receive. Matrix leaves
        remain opaque, while each dynamic coefficient renders as a named
        function of time.
        """
        from quchip.declarative.expr import PhysicsExpr

        expressions: list[PhysicsExpr] = []
        for index, static_term in enumerate(self.static_terms):
            tag = static_term.operator.tag or static_term.origin
            operator = PhysicsExpr.from_matrix(
                static_term.operator.to_dense() / TWO_PI,
                labels=static_term.operator.subsystem_labels,
                dims=static_term.operator.dims,
                name=r"\hat H_0" if tag == "H0" else rf"\hat H_{{{tag},{index}}}",
            )
            expressions.append(static_term.coefficient * operator)
        for index, dynamic_term in enumerate(self.dynamic_terms):
            tag = dynamic_term.tag or dynamic_term.operator.tag or dynamic_term.origin
            operator = PhysicsExpr.from_matrix(
                dynamic_term.operator.to_dense() / TWO_PI,
                labels=dynamic_term.operator.subsystem_labels,
                dims=dynamic_term.operator.dims,
                name=rf"\hat H_{{{tag},{index}}}",
            )
            signal = PhysicsExpr.from_signal(
                dynamic_term.time_dependence.signal,
                name=rf"f_{{{tag},{index}}}",
            )
            expressions.append(signal * operator)
        if not expressions:
            raise ValueError("EngineResult contains no Hamiltonian terms.")
        return sum(expressions[1:], start=expressions[0])

    def latex(self) -> str:
        """Render the canonical Hamiltonian with named time functions."""
        return self.hamiltonian().latex()

    def _repr_latex_(self) -> str:
        return f"${self.latex()}$"

    def dropped_terms_summary(self) -> str:
        """Format :attr:`dropped_terms` as a multi-line human-readable string.

        Traced numeric values print as ``traced`` and are
        not concretized.
        """
        if not self.dropped_terms:
            return "No dropped terms."

        def _fmt(value: Any) -> str:
            concrete = maybe_concrete_scalar(value)
            return f"{concrete:.6g} GHz" if concrete is not None else "traced"

        lines = [f"{len(self.dropped_terms)} term(s) dropped:"]
        for term in self.dropped_terms:
            extras = [
                f"{name} {_fmt(value)}"
                for name, value in (
                    ("amp", term.amplitude), ("detuning", term.frequency),
                    ("carrier", term.frame_frequency if term.frequency is None else None),
                )
                if value is not None
            ]
            detail = f"{term.reason}; {', '.join(extras)}" if extras else term.reason
            lines.append(f"  [{term.source}] {term.operator}  ({detail})")
        return "\n".join(lines)


def aggregate_batch_metadata(engine_results: list[EngineResult]) -> dict[str, Any]:
    """Conservatively combine advisory solver hints across batch points.

    Parameters
    ----------
    engine_results : list of EngineResult
        Resolved models of the batch points, with at least one entry.
    """
    metadata = dict(engine_results[0].metadata)
    for key in ("max_carrier_freq_ghz", "spectral_bound_ghz", "max_step_ns"):
        metadata.pop(key, None)

    for key in ("max_carrier_freq_ghz", "spectral_bound_ghz"):
        values = [result.metadata[key] for result in engine_results if key in result.metadata]
        if values:
            metadata[key] = max(values)

    step_values = [result.metadata.get("max_step_ns") for result in engine_results]
    non_none = [value for value in step_values if value is not None]
    if len(non_none) == len(step_values) and non_none:
        metadata["max_step_ns"] = min(non_none)
    return metadata


# ── Compiled Sweep Templates ────────────────────────────────────────
#
# Pure caches reused across homogeneous drive sweeps: the underlying
# physics is fully defined by assembly. A sweep over envelope parameters,
# drive frequencies, phases, or frame scalars leaves every
# CanonicalOperator invariant and changes only the signal-program leaves
# that describe f(t). Produced by
# assembly.compile_hamiltonian_template and instantiated per sweep
# point by assembly.instantiate_engine_result, so a
# single JAX ``jit`` trace covers every variant in a homogeneous sweep.


@dataclass(frozen=True)
class HamiltonianTemplate:
    """Captured chip physics and pre-embedded bands for homogeneous drive sweeps.

    ``base_result`` owns invariant operators, channels, bases and diagnostics.
    Reference operations and delivered keys guard the routing and pulse topology.
    Only signal-program leaves are rebuilt for each variant.
    """

    base_result: EngineResult
    drive_terms: tuple[Any, ...] = ()               # tuple[assembly.CompiledDriveTerm, ...]
    coherent_terms: tuple[Any, ...] = ()            # tuple[assembly.CompiledCoherentTerm, ...]
    reference_drive_ops: tuple[Any, ...] = ()       # tuple[DriveOp, ...]
    delivered_keys: frozenset[SignalKey] = frozenset()


# ── Frame Types ─────────────────────────────────────────────────────

# Python's type system cannot express "scalar-like with JAX tracer support",
# so _is_scalar_like() is the runtime check.
ScalarLike = int | float

if TYPE_CHECKING:
    FrameSpec: TypeAlias = Literal["lab", "rotating", "auto"] | ScalarLike | dict[str | BaseDevice, ScalarLike]


def _is_scalar_like(value: Any) -> bool:
    """Python scalar or 0-d array (including JAX tracers)."""
    return getattr(value, "shape", None) == () or isinstance(value, (int, float))


@dataclass(frozen=True)
class ResolvedFrame:
    """Resolved per-device frame information.

    Describes the rotating-frame transformation applied uniformly to the
    chip. The static Hamiltonian gets the counter-term ``−Σᵢ ω_frame,ᵢ nᵢ``,
    and solves and results keep states in this integration frame.

    Attributes
    ----------
    frequencies : dict
        Integration-frame frequency ``ω_frame`` of each device label, in GHz.
    demod_freqs : dict
        ``reference_freq − ω_frame`` of each device label, in GHz. After the
        solve, this frequency rotates expectations back into the user's
        control frame. ``reference_freq`` is the device attribute (see
        :attr:`~quchip.devices.base.BaseDevice.reference_freq`), which
        defaults to the dressed drive frequency.
    mode : str
        One of ``"lab"``, ``"rotating"``, ``"auto"``, ``"float"`` and ``"dict"``.
    plan : FramePlan or None
        The :class:`~quchip.engine.frames.FramePlan` selected for ``"auto"``,
        or None for an explicit frame.
    """

    frequencies: dict[str, Any]
    demod_freqs: dict[str, Any]
    mode: str
    plan: FramePlan | None = None


# ── Solve Problem ───────────────────────────────────────────────────


def _solver_of(chip: Any) -> Any:
    """Return the backend that solves a problem of *chip*.

    Inside one of the chip's own calls, and on an install without a solver
    library, ``chip.backend`` is the array kernel, which has no solver. The
    chip then names its solver backend, or raises the ``ImportError`` of the
    missing library.
    """
    from quchip.algebra.array import ArrayAlgebra

    backend = chip.backend
    if isinstance(backend, ArrayAlgebra):
        from quchip.chip.chip import solver_backend

        return solver_backend(chip)
    return backend


def _reject_backend_option(options: dict[str, Any], *, cls_name: str) -> dict[str, Any]:
    """Reject a chip-owned ``"backend"`` key and return a defensive copy of ``options``.

    Backend selection is chip-owned, so a ``"backend"`` key in solver options
    violates that rule. The returned dict is a fresh copy so callers cannot
    mutate the stored options after construction.
    """
    if "backend" in options:
        raise ValueError(
            f"{cls_name}.options must not contain 'backend'. "
            "Backend selection is chip-owned -- use chip.backend instead."
        )
    return dict(options)


StateStorage: TypeAlias = Literal["all", "final", "none"]


@dataclass(frozen=True)
class SolveProblem:
    """Immutable simulation request handed from the chip pipeline to a backend.

    Backend selection is captured separately from ``options``.
    ``e_ops_meta`` reconstructs flattened band expectations into public
    dict-keyed observables.

    Attributes
    ----------
    chip : Chip
        Source chip captured by the request.
    engine_result : EngineResult
        Frozen resolved physics.
    initial_state : state_like
        Initial ket or density matrix in solver coordinates.
    tlist : array_like
        Solver times in ns.
    e_ops : sequence or None
        Backend-ready expectation operators.
    e_ops_meta : object or None
        Metadata used to reconstruct public observables.
    resolved_frame : ResolvedFrame
        Captured integration and demodulation frame.
    solver : str or None
        Explicit solver selection.
    options : dict
        Backend solver options. A ``"backend"`` key is rejected.
    run_args : dict
        Native trajectory call keywords, separate from integrator options.
    monitoring : dict or None
        Captured channel-index to (efficiency, phase) selection. Prepare it with with_monitoring().
    truncation : object or None
        Captured boundary-population plan.
    states : {"all", "final", "none"} or None
        None keeps native stochastic defaults. Deterministic requests resolve it to all.
    backend : Backend
        Captured backend owner.
    device_info : tuple
        Device labels and computational flags in subsystem order.
    """

    chip: Any  # Chip (typed as Any to avoid runtime import cycles)
    engine_result: Any  # EngineResult
    initial_state: Any
    tlist: Any
    e_ops: Any = None
    e_ops_meta: Any = None
    resolved_frame: Any = None
    solver: str | None = None
    options: dict[str, Any] = field(default_factory=dict)
    truncation: Any = field(default=None, repr=False, compare=False, kw_only=True)
    states: StateStorage | None = field(default=None, kw_only=True)
    run_args: dict[str, Any] = field(default_factory=dict, kw_only=True)
    monitoring: dict[int, tuple[Any, Any]] | None = field(default=None, kw_only=True)
    backend: Any = field(default=None, repr=False, compare=False, kw_only=True)
    device_info: tuple[tuple[str, bool], ...] = field(default=(), kw_only=True)

    @property
    def stochastic(self) -> bool:
        """Return if an explicitly selected native solver produces trajectories."""
        return self.solver not in (None, "sesolve", "mesolve")

    @property
    def dissipation(self) -> bool:
        """Return if this calculation includes the resolved dissipators."""
        return self.engine_result.dissipation

    def solver_name(self, backend: Any) -> str:
        """Return the selected solver name.

        An explicit ``solver`` takes precedence, but ``sesolve`` is rejected for a density
        matrix. Otherwise, select ``sesolve`` only for a ket with no collapse terms, and
        ``mesolve`` for a density matrix or any problem with collapse terms.

        Parameters
        ----------
        backend : Backend
            Backend used to classify the initial state.
        """
        is_ket = backend.is_ket(self.initial_state)
        if self.solver is not None:
            if self.solver == "sesolve" and not is_ket:
                raise ValueError("sesolve evolves kets only; a density matrix needs mesolve.")
            if self.solver == "sesolve" and self.engine_result.collapse_terms:
                raise ValueError(
                    "sesolve cannot include dissipation; use mesolve or explicitly build with dissipation=False."
                )
            return self.solver
        return "sesolve" if is_ket and not self.engine_result.collapse_terms else "mesolve"

    def __post_init__(self) -> None:
        if self.solver not in (None, "sesolve", "mesolve", "mcsolve", "ssesolve", "smesolve",
                               "jssesolve", "dssesolve", "dsmesolve"):
            raise ValueError(f"Unknown solver {self.solver!r}.")
        if self.run_args and not self.stochastic:
            raise ValueError("run_args requires an explicitly selected native trajectory solver.")
        if self.states is None and not self.stochastic:
            object.__setattr__(self, "states", "all")
        if self.states not in (None, "all", "final", "none"):
            raise ValueError('states must be "all", "final", or "none".')
        options = _reject_backend_option(self.options, cls_name="SolveProblem")
        if "t0" in options:
            raise ValueError("The initial-state time is tlist[0]; set tlist instead of option 't0'.")
        if not self.stochastic and {"store_states", "store_final_state"} & options.keys():
            raise ValueError('Use states="all"|"final"|"none" instead of storage flags in options.')
        reserved = {"H", "state", "psi0", "rho0", "tlist", "tsave", "e_ops", "exp_ops", "options",
                    "c_ops", "sc_ops", "jump_ops"} & self.run_args.keys()
        if reserved:
            raise ValueError(f"run_args cannot override assembled inputs: {sorted(reserved)}")
        object.__setattr__(self, "options", options)
        for name in ("monitoring", "run_args", "options", "tlist", "e_ops"):
            object.__setattr__(self, name, capture_solve_input(getattr(self, name)))
        if self.backend is None and self.chip is not None:
            object.__setattr__(self, "backend", _solver_of(self.chip))
        if not self.device_info:
            object.__setattr__(self, "device_info", tuple(
                (device.label, device.computational) for device in getattr(self.chip, "devices", ())
            ))
        if self.truncation is None and self.chip is not None and isinstance(self.engine_result, EngineResult):
            from quchip.dynamics.truncation import capture_truncation

            object.__setattr__(self, "truncation", capture_truncation(self.chip, self.engine_result))
        copy_state = getattr(self.initial_state, "copy", None)
        if copy_state is not None:
            object.__setattr__(self, "initial_state", copy_state())


@dataclass(frozen=True)
class LinearResponseProblem:
    """Passive-linear input-output request handed to a backend.

    ``hamiltonian`` is the number-conserving mode matrix in angular units. For a
    weak probe of an excitation-conserving chip, it is the chip's one-excitation
    block, which can carry a non-Hermitian part from number-conserving channels.
    ``couplings`` stacks the channel rows of ``L = C a``. ``scattering`` is the
    complete instantaneous SLH matrix, including hidden vacuum and loss
    channels. Frequencies remain ordinary GHz at the public boundary.
    ``plane_indices`` selects the external channels used as matrix rows and
    columns. ``inbound_transfer`` and ``outbound_transfer`` contain the
    per-frequency reference factors for each external channel. Backends return
    the undecorated Markov response, and the engine applies both factors.

    Attributes
    ----------
    frequencies : array_like
        Probe frequencies in GHz.
    mode_labels : tuple of str
        Linear Fock modes, or the devices whose first excited levels span the
        one-excitation states, in matrix order.
    hamiltonian : array_like
        Number-conserving mode matrix in rad/ns.
    couplings : array_like
        Channel-to-mode coupling matrix in ``1/sqrt(ns)``.
    scattering : array_like
        Instantaneous SLH scattering matrix.
    plane_indices : tuple of int
        External channel indices used for result rows and columns.
    inbound_transfer, outbound_transfer : array_like
        Frequency-dependent external reference factors.
    field_channels : tuple of FieldChannel
        Captured input field states.
    """

    frequencies: Any
    mode_labels: tuple[str, ...]
    hamiltonian: Any
    couplings: Any
    scattering: Any
    plane_indices: tuple[int, ...]
    inbound_transfer: Any
    outbound_transfer: Any
    field_channels: tuple[FieldChannel, ...] = ()


@dataclass(frozen=True)
class CoherenceResponseProblem:
    """Frequency response on adjacent excitation-sector coherences.

    Attributes
    ----------
    frequencies : array_like
        Probe frequencies in GHz.
    hamiltonians : tuple of array_like
        Sector Hamiltonians in rad/ns, ordered by excitation number from zero.
    lowering : tuple of array_like
        Channel blocks from N to N-1, shaped (channels, d[N-1], d[N]).
        Entry zero is unused and has zero rows.
    conserving : tuple of array_like
        Number-conserving channel blocks, shaped (conserving_channels, d[N], d[N]).
    sources : tuple of array_like
        Negative probe commutators on (N,N-1), shaped (d[N], d[N-1], inputs).
        Entry zero is unused and has zero columns.
    scattering : array_like
        Complete instantaneous SLH scattering matrix.
    plane_indices : tuple of int
        Selected external channels in input and output order.
    inbound_transfer, outbound_transfer : array_like
        Reference-plane transfer factors, shaped (frequencies, channels).
    """

    frequencies: Any
    hamiltonians: tuple[Any, ...]
    lowering: tuple[Any, ...]
    conserving: tuple[Any, ...]
    sources: tuple[Any, ...]
    scattering: Any
    plane_indices: tuple[int, ...]
    inbound_transfer: Any
    outbound_transfer: Any


@dataclass(frozen=True)
class SteadyStateProblem:
    """Immutable static Lindblad request handed from a chip to its backend.

    Attributes
    ----------
    chip : Chip
        Source chip captured by the request.
    engine_result : EngineResult
        Frozen static resolved physics.
    e_ops : sequence or None
        Backend-ready expectation operators.
    e_ops_meta : object or None
        Metadata used to reconstruct public observables.
    resolved_frame : ResolvedFrame
        Captured stationary frame.
    options : dict
        Backend solver options.
    backend : Backend
        Captured backend owner.
    device_info : tuple
        Device labels and computational flags in subsystem order.
    """

    chip: Any
    engine_result: EngineResult
    e_ops: Any = None
    e_ops_meta: Any = None
    resolved_frame: Any = None
    options: dict[str, Any] = field(default_factory=dict)
    backend: Any = field(default=None, repr=False, compare=False, kw_only=True)
    device_info: tuple[tuple[str, bool], ...] = field(default=(), kw_only=True)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "options",
            capture_solve_input(_reject_backend_option(self.options, cls_name="SteadyStateProblem")),
        )
        object.__setattr__(self, "e_ops", capture_solve_input(self.e_ops))
        if self.backend is None:
            object.__setattr__(self, "backend", _solver_of(self.chip))
        if not self.device_info:
            object.__setattr__(self, "device_info", tuple(
                (device.label, device.computational) for device in self.chip.devices
            ))


@dataclass(frozen=True)
class SolveBatch:
    """Explicit solve problems sharing one dispatch owner and sweep shape.

    Attributes
    ----------
    chip : Chip
        Source chip for the batch.
    problems : tuple of SolveProblem
        Compatible frozen requests in flat sweep order.
    params : array_like or None
        Bound parameter mappings on the sweep grid.
    shape : tuple of int
        Sweep-grid shape.
    axes : tuple
        Named sweep-axis metadata.
    """

    chip: Any
    problems: tuple[SolveProblem, ...]
    params: Any = None
    shape: tuple[int, ...] = ()
    axes: tuple[tuple[str, Any], ...] = ()
    # Original collection coordinates for errors raised during compiled execution.
    _failure_context: tuple[tuple[int, dict[str, Any]], ...] = field(default=(), repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "axes", capture_solve_input(self.axes))
        if not self.problems:
            return
        reference = self.problems[0]
        expected_dynamic = len(reference.engine_result.dynamic_terms)
        expected_dims = tuple(reference.engine_result.dims)
        for index, problem in enumerate(self.problems):
            if problem.backend is not reference.backend:
                raise ValueError("Every SolveProblem in a SolveBatch must share a captured backend.")
            actual_dynamic = len(problem.engine_result.dynamic_terms)
            if actual_dynamic != expected_dynamic:
                raise ValueError(
                    f"SolveProblem {index} has {actual_dynamic} dynamic terms; expected {expected_dynamic}."
                )
            if tuple(problem.engine_result.dims) != expected_dims:
                raise ValueError(
                    f"SolveProblem {index} has dims {tuple(problem.engine_result.dims)}; "
                    f"expected {expected_dims}. Structural settings cannot vary in a SolveBatch."
                )
            if (problem.solver != reference.solver or problem.options != reference.options
                    or problem.states != reference.states):
                raise ValueError("Every SolveProblem in a SolveBatch must share solver options.")
            if (problem.tlist is not reference.tlist
                    and not contains_tracer((problem.tlist, reference.tlist))
                    and np.array_equal(np.asarray(problem.tlist), np.asarray(reference.tlist))):
                object.__setattr__(problem, "tlist", reference.tlist)

    @property
    def has_shared_tlist(self) -> bool:
        """Return if every point has the same captured time grid."""
        return all(problem.tlist is self.problems[0].tlist for problem in self.problems)

    @property
    def batch_size(self) -> int:
        return len(self.problems)

    @property
    def initial_states(self) -> tuple[Any, ...]:
        return tuple(problem.initial_state for problem in self.problems)

    @property
    def tlist(self) -> Any:
        if not self.has_shared_tlist:
            raise ValueError("Batch points have different time grids; inspect each problem's tlist.")
        return self.problems[0].tlist

    def signals_for(self, slot: int) -> tuple[ScalarModulation, ...]:
        """Return one dynamic slot across all batch points.

        Parameters
        ----------
        slot : int
            Dynamic-term index.
        """
        return tuple(
            problem.engine_result.dynamic_terms[slot].time_dependence
            for problem in self.problems
        )

    def __len__(self) -> int:
        return self.batch_size

    def __iter__(self) -> Iterator[SolveProblem]:
        for index in range(self.batch_size):
            yield self.element(index)

    def __getitem__(self, item: Any) -> Any:
        if isinstance(item, slice):
            return [self.element(index) for index in range(*item.indices(self.batch_size))]
        return self.element(item)

    def params_at(self, point: int | tuple[int, ...]) -> dict[str, Any]:
        """Return sweep values at one grid coordinate.

        Parameters
        ----------
        point : int or tuple of int
            Flat index or multidimensional sweep coordinate.
        """
        if self.params is None:
            return {}
        if self.shape == ():
            if point not in (0, ()):
                raise IndexError(f"Scalar batch only accepts 0 or (), got {point!r}")
            return dict(self.params.item().items())
        coordinate = point if isinstance(point, tuple) else np.unravel_index(point, self.shape)
        return dict(self.params[coordinate].items())

    def element(self, index: int) -> SolveProblem:
        """Return one solve request by flat batch index.

        Parameters
        ----------
        index : int
            Flat batch index.
        """
        return self.problems[index]


# ── Moved names ─────────────────────────────────────────────────────

# The names that moved out of this module, by their new module. The private
# names are listed too, so that a pickle or a test that names them still loads.
_MOVED_TO_SIGNALS = frozenset({
    "Add", "Carrier", "CarrierBand", "CoefficientRef", "Conjugate", "Constant", "EnvelopeRef", "ImagPart",
    "Multiply", "PolarScale", "RealPart", "ScalarModulation", "Scale", "Shift", "SignalNode", "SignalPower",
    "SignalProgram", "Window", "_cancel_opposing_carriers", "_contains_carrier", "_freq_key", "_imaginary_exp",
    "_mul_envelope", "_pytree_field_names", "_shift_phase", "_unit_phase", "decompose_carrier_bands",
    "evaluate_signal_program", "signal_children", "signal_window_bounds", "simplify_signal",
})
_MOVED_TO_CONTROL_OPS = frozenset({
    "CoherentOp", "ControlOp", "DriveOp",
})


def __getattr__(name: str) -> Any:
    """Return a name that moved to another module, with a ``DeprecationWarning``."""
    new: ModuleType
    if name in _MOVED_TO_SIGNALS:
        from quchip.declarative import signals as new
    elif name in _MOVED_TO_CONTROL_OPS:
        from quchip.control import ops as new
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    warn_renamed(f"{__name__}.{name}", f"{new.__name__}.{name}", removal="0.7.0")
    return getattr(new, name)
