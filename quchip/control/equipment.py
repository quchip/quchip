"""Control-equipment container: drive lines and signal chain.

This container, not the individual drives, owns the signal transforms.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from quchip.control.drive import BaseDrive, CouplingDrive
from quchip.declarative.parameters import parameter, setting
from quchip.control.signal import Crosstalk, Delay, Gain, SignalMap, SignalTransform
from quchip.utils.jax_utils import (
    is_jax_array as _is_traced,
    maybe_concrete_scalar,
    select_array_module as _select_array_module,
)


class CrosstalkMatrix(SignalTransform, serializable=True, type_key="quchip.control.equipment.CrosstalkMatrix"):
    """Dense crosstalk transform and its matrix form in control-line order.

    Attributes
    ----------
    labels : tuple[str, ...]
        Distinct drive labels in matrix order. Row and column ``i``
        correspond to ``labels[i]``.
    beta : Any
        ``[n, n]`` amplitude matrix. ``beta[i, j]`` is the leakage amplitude
        from source ``labels[j]`` onto victim ``labels[i]`` (column = source,
        row = victim). Diagonal entries are self-coupling, ``1.0`` by
        convention.
    theta : Any
        ``[n, n]`` phase matrix (radians), same indexing as ``beta``.
    delay : Any
        ``[n, n]`` delay matrix (ns), same indexing as ``beta``.

    Notes
    -----
    Every off-diagonal edge reads the same input signal map, so reciprocal
    entries form one linear mixing stage and do not recursively leak each
    other's output. Matrix entries keep end-to-end JAX traceability.
    """

    linear_time_invariant = True
    # Matrix entries go directly into the signal-program IR
    # (`PolarScale`/`Shift`), which is what keeps end-to-end JAX traceability.

    labels: tuple[str, ...] = setting()
    beta: Any = parameter()
    theta: Any = parameter()
    delay: Any = parameter()

    def __init__(self, labels: tuple[str, ...], beta: Any, theta: Any, delay: Any) -> None:
        super().__init__(labels=tuple(labels), beta=beta, theta=theta, delay=delay)

    def validate(self) -> None:
        """Check that all crosstalk matrices match the defined line order."""
        if len(set(self.labels)) != len(self.labels):
            raise ValueError(f"Crosstalk matrix labels must be distinct, got {self.labels}.")
        shape = (len(self.labels), len(self.labels))
        for name in ("beta", "theta", "delay"):
            matrix = getattr(self, name)
            if getattr(matrix, "shape", None) != shape:
                raise ValueError(f"{name} matrix shape {getattr(matrix, 'shape', None)} does not match {shape}")

    def apply(self, signals: SignalMap) -> SignalMap:
        """Apply all directed leakage edges to one shared input snapshot.

        Parameters
        ----------
        signals : SignalMap
            Signals keyed by ``(line, source_index)``.
        """
        output = dict(signals)
        line_index = {label: index for index, label in enumerate(self.labels)}
        for key, signal in signals.items():
            source_index = line_index.get(key[0])
            if source_index is None:
                continue
            for victim_index, victim in enumerate(self.labels):
                if victim_index == source_index:
                    continue
                leaked = signal.shifted(
                    self.delay[victim_index, source_index]
                ).polar_scaled(
                    self.beta[victim_index, source_index],
                    self.theta[victim_index, source_index],
                )
                victim_key = (victim, key[1])
                existing = output.get(victim_key)
                output[victim_key] = leaked if existing is None else existing + leaked
        return output

    def referenced_lines(self) -> tuple[str, ...]:
        """Return drive labels referenced by this transform."""
        return self.labels

    def without_line(self, line: str) -> "CrosstalkMatrix | None":
        """Return a copy with ``line`` removed, or ``None`` below two lines.

        Parameters
        ----------
        line : str
            Drive label to remove.
        """
        if line not in self.labels:
            return self
        keep = [index for index, label in enumerate(self.labels) if label != line]
        if len(keep) < 2:
            return None
        labels = tuple(self.labels[index] for index in keep)
        return type(self)(
            labels=labels,
            beta=self.beta[keep][:, keep],
            theta=self.theta[keep][:, keep],
            delay=self.delay[keep][:, keep],
        )

    def edges(self) -> list[Crosstalk]:
        """Return the directed crosstalk edges used by topology and visualization."""
        return [
            Crosstalk(
                source=self.labels[source],
                victim=self.labels[victim],
                beta=self.beta[victim, source],
                theta=self.theta[victim, source],
                delay=self.delay[victim, source],
            )
            for victim in range(len(self.labels))
            for source in range(len(self.labels))
            if victim != source
        ]


def _leaves(value: Any):
    if isinstance(value, (list, tuple)):
        for item in value:
            yield from _leaves(item)
    else:
        yield value


def _is_zero(value: Any) -> bool:
    """Return whether *value* is a concrete zero, so that a traced value always counts as an edge."""
    concrete = maybe_concrete_scalar(value)
    return concrete is not None and concrete == 0


def _active_edges(transform: Crosstalk | CrosstalkMatrix) -> list[Crosstalk]:
    """Ignore the same concrete zero paths when extracting and replacing a crosstalk stage."""
    stage = [transform] if isinstance(transform, Crosstalk) else transform.edges()
    return [edge for edge in stage if not _is_zero(edge.beta)]


def _same(a: Any, b: Any) -> bool:
    """Return whether two edge values are the same object or equal concrete scalars."""
    if a is b:
        return True
    ca, cb = maybe_concrete_scalar(a), maybe_concrete_scalar(b)
    return ca is not None and cb is not None and ca == cb


def _combined_edge(pair: list[Crosstalk]) -> tuple[Any, Any, Any]:
    """Return the (beta, theta, delay) of repeated edges on one pair, which add as phasors."""
    first = pair[0]
    if len(pair) == 1:
        return first.beta, first.theta, first.delay
    if not all(_same(t.delay, first.delay) for t in pair):
        raise ValueError(
            f"The crosstalk edges {first.source} -> {first.victim} have different delays, so one "
            "crosstalk matrix cannot represent them."
        )
    if all(_same(t.theta, first.theta) for t in pair):
        return sum((t.beta for t in pair[1:]), first.beta), first.theta, first.delay
    xp = _select_array_module(any(_is_traced(v) for t in pair for v in (t.beta, t.theta)))
    phasor = sum(t.beta * xp.exp(1j * xp.asarray(t.theta)) for t in pair)
    return xp.abs(phasor), xp.angle(phasor), first.delay


def _as_matrix(matrix: Any) -> Any:
    """Return *matrix* as an array, with nested sequences stacked and tracers preserved."""
    if matrix is None or hasattr(matrix, "shape"):
        return matrix
    traced = any(_is_traced(leaf) for leaf in _leaves(matrix) if hasattr(leaf, "shape"))
    return _select_array_module(traced).asarray(matrix, dtype=float)

class ControlEquipment:
    """Ordered drive lines plus a sequence of signal-chain transforms.

    The equipment passes complete analytic signals through ``signal_chain``
    before the destination drives build their Hamiltonian terms.

    Parameters
    ----------
    lines : list of BaseDrive
        Drive lines in wiring order.
    signal_chain : list of SignalTransform, optional
        Sequential transforms applied after scheduling.
    """

    def __init__(
        self,
        lines: list[BaseDrive],
        *,
        signal_chain: list[SignalTransform] | None = None,
    ) -> None:
        invalid = [line for line in lines if not isinstance(line, BaseDrive)]
        if invalid:
            raise TypeError(
                "ControlEquipment lines must be BaseDrive instances; coherent field "
                "inputs are scheduled directly and propagate through PortNetwork."
            )
        self._lines = list(lines)
        self._signal_chain = list(signal_chain) if signal_chain else []

    @property
    def lines(self) -> list[BaseDrive]:
        """Ordered drive lines (defensive copy)."""
        return list(self._lines)

    @property
    def signal_chain(self) -> list[SignalTransform]:
        """Signal-chain transforms (defensive copy)."""
        return list(self._signal_chain)

    def _require_lines(self, labels: Iterable[str]) -> None:
        """Check each referenced line before changing the equipment or attaching it to a chip."""
        available = {line.label for line in self._lines}
        for label in labels:
            if label not in available:
                raise ValueError(
                    f"Signal chain references drive '{label}' not in equipment. Available: {sorted(available)}"
                )

    def _unresolved_lines(self) -> list[str]:
        """Find intermediate names with no input or no output in the ordered signal chain."""
        wired = {line.label for line in self._lines}
        if all(label in wired for transform in self._signal_chain for label in transform.referenced_lines()):
            return []
        stages: list[list[tuple[str, str]]] = []
        for transform in self._signal_chain:
            if type(transform) is Crosstalk or type(transform) is CrosstalkMatrix:
                stages.append([(edge.source, edge.victim) for edge in _active_edges(transform)])
            elif type(transform) is Delay or type(transform) is Gain:
                stages.append([(transform.line, transform.line)])
            else:
                # A custom transform can produce and consume additional signals.
                return []
        missing: set[str] = set()
        reached = set(wired)
        for edges in stages:
            missing.update(source for source, _ in edges if source not in reached)
            # A matrix reads all sources before writing any of its outputs.
            reached.update({target for source, target in edges if source in reached})
        needed = set(wired)
        for edges in reversed(stages):
            missing.update(target for _, target in edges if target not in needed)
            needed.update({source for source, target in edges if target in needed})
        return sorted(missing)

    def apply_signal_chain(self, signals: SignalMap) -> SignalMap:
        """Apply every signal-chain transform to *signals*, in order.

        Each transform receives the output of the previous one, so transforms
        compose sequentially and the order of :attr:`signal_chain` affects the
        result. For example, a :class:`Delay` applied before a :class:`Gain`
        sees the undelayed signal.

        Parameters
        ----------
        signals : SignalMap
            ``{(line_label, source_index): AnalyticSignal}`` map.
            ``source_index`` distinguishes scheduled pulses through mixing.

        Returns
        -------
        SignalMap
            Transformed signal map, which can contain keys absent from
            *signals*. For example, a :class:`Crosstalk` transform adds an
            entry under the victim drive's label for every source entry it
            leaks from.
        """
        built = dict(signals)
        for transform in self._signal_chain:
            built = transform.apply(built)
        return built

    def tone_transfer(self, line: str, frequency: Any) -> dict[str, Any]:
        """Return the complex transfer of a tone at ``frequency`` from ``line`` to each line it reaches.

        The tone ``exp(-2πi f t)`` on ``line`` passes through the whole signal
        chain, and the value on each reached line at ``t = 0`` is that line's
        transfer ``H(f)``. A transform that acts on the tone must set
        ``linear_time_invariant``, since only then is the output the same tone
        times ``H(f)``.

        Parameters
        ----------
        line : str
            Label of the line that plays the tone.
        frequency : scalar
            Tone frequency in GHz.

        Raises
        ------
        ValueError
            If a transform that acts on the tone is not linear and time-invariant.
        """
        import jax.numpy as jnp

        from quchip.control.signal import AnalyticSignal
        from quchip.declarative.signals import Carrier
        from quchip.utils.constants import TWO_PI

        signals: SignalMap = {(line, 0): AnalyticSignal(Carrier(freq=TWO_PI * frequency, sign=-1), carrier=frequency)}
        for transform in self._signal_chain:
            reached = {key[0] for key in signals}
            if not transform.linear_time_invariant and reached & set(transform.referenced_lines()):
                raise ValueError(
                    f"{type(transform).__name__} acts on the signal of line {line!r} but does not set "
                    "linear_time_invariant, so the chain has no single transfer at the drive frequency."
                )
            signals = transform.apply(signals)
        transfer: dict[str, Any] = {}
        for (label, _), signal in signals.items():
            # JAX evaluates traced transform parameters as well as concrete ones.
            value = signal.evaluate(0.0, xp=jnp)
            transfer[label] = value if label not in transfer else transfer[label] + value
        return transfer

    @property
    def crosstalks(self) -> list[Crosstalk]:
        """Directed crosstalk edges represented by the signal chain."""
        edges: list[Crosstalk] = []
        for transform in self._signal_chain:
            if isinstance(transform, Crosstalk):
                edges.append(transform)
            elif isinstance(transform, CrosstalkMatrix):
                edges.extend(transform.edges())
        return edges

    def crosstalk_matrix(self) -> CrosstalkMatrix:
        """Return the :class:`Crosstalk` transforms as a dense matrix.

        The matrix uses wiring order (``self.lines``) as the stable axis
        ordering. Column index = source drive, row index = victim drive.
        Diagonal entries are ``beta=1``, ``theta=0``, ``delay=0`` by convention
        (self-coupling). Off-diagonal entries aggregate every
        :class:`Crosstalk` transform in the signal chain. Lines with no
        corresponding transform contribute zeros.

        Repeated edges on one pair add as phasors when they share a delay.
        A common phase allows a signed sum of amplitudes. For different
        phases, extraction uses the magnitude and angle of the sum. At
        exact cancellation the waveform is correct but the angle is
        undefined. Differentiating through extraction and replacement
        can then give NaN. For gradients there, use :meth:`tone_transfer`
        on the original edges.
        Edges with a known zero amplitude are ignored. A traced amplitude
        counts as an edge even if it will evaluate to zero.
        Non-:class:`Crosstalk` transforms (``Gain``, ``Delay``) before or after
        the crosstalk transforms are ignored here, because the matrix holds only
        the crosstalk edges.

        Returns
        -------
        CrosstalkMatrix
            ``labels`` (wiring order), ``beta``, ``theta``, ``delay``
            as ``[n, n]`` arrays. Arrays use ``jax.numpy`` when any
            stored entry is a JAX tracer or array, otherwise
            ``numpy``.

        Raises
        ------
        ValueError
            If an active edge uses an intermediate name outside the wired
            axes, feeds its own source, reads a line an earlier stage
            wrote or shares a pair with an edge of different delay. Also if
            another transform sits between two active crosstalk stages.
            One matrix has unit diagonal and reads a single input snapshot.
        """
        labels = tuple(line.label for line in self._lines)
        index = {label: i for i, label in enumerate(labels)}
        n = len(labels)

        edges: dict[tuple[int, int], list[Crosstalk]] = {}
        written: dict[str, Crosstalk] = {}
        between: SignalTransform | None = None
        for transform in self._signal_chain:
            if not isinstance(transform, (Crosstalk, CrosstalkMatrix)):
                if written:
                    between = transform
                continue
            stage = _active_edges(transform)
            for t in stage:
                if t.source not in index or t.victim not in index:
                    raise ValueError(
                        f"Crosstalk {t.source} -> {t.victim} uses a line outside the wired axes {labels}. "
                        "Keep the signal chain to preserve this path."
                    )
            if stage and between is not None:
                raise ValueError(
                    f"{type(between).__name__} on {list(between.referenced_lines())} sits between two "
                    "crosstalk transforms, so one crosstalk matrix cannot represent the chain."
                )
            for t in stage:
                if t.source == t.victim:
                    raise ValueError(
                        f"Crosstalk {t.source} -> {t.victim} feeds its own source, "
                        "which a crosstalk matrix with unit diagonal cannot represent."
                    )
                if t.source in written:
                    earlier = written[t.source]
                    raise ValueError(
                        f"Crosstalk {t.source} -> {t.victim} reads line {t.source!r} after the crosstalk "
                        f"{earlier.source} -> {earlier.victim} wrote it, so one crosstalk matrix cannot "
                        "represent the chain."
                    )
                edges.setdefault((index[t.victim], index[t.source]), []).append(t)
            written.update((t.victim, t) for t in stage)

        entries = {key: _combined_edge(pair) for key, pair in edges.items()}
        any_traced = any(_is_traced(val) for entry in entries.values() for val in entry)
        xp = _select_array_module(any_traced)

        grid = [[entries.get((i, j), (float(i == j), 0.0, 0.0)) for j in range(n)] for i in range(n)]
        beta, theta, delay = (
            xp.asarray([[cell[field] for cell in row] for row in grid], dtype=float).reshape(n, n)
            for field in range(3)
        )
        return CrosstalkMatrix(labels=labels, beta=beta, theta=theta, delay=delay)

    def set_crosstalk_matrix(
        self,
        beta: Any,
        theta: Any | None = None,
        delay: Any | None = None,
        *,
        labels: tuple[str, ...] | list[str] | None = None,
    ) -> None:
        """Rebuild the crosstalk edges from dense matrices.

        Removes every crosstalk transform currently in the signal chain and
        puts one :class:`CrosstalkMatrix` at the first stage with a nonzero
        or traced edge. If all stages are identities, the matrix takes the
        first stage's place. With no crosstalk it goes at the end. Other
        transforms (``Gain``, ``Delay``, and user-defined subclasses) stay
        in their order.

        Parameters
        ----------
        beta : Any
            ``[n, n]`` amplitude matrix. ``beta[i, j]`` is emitted as
            the leakage amplitude from source ``labels[j]`` onto victim
            ``labels[i]``. Diagonal entries are ignored (self-coupling
            belongs to the drive itself, not to a crosstalk edge).
        theta : Any, optional
            ``[n, n]`` phase matrix (radians). Defaults to zeros.
        delay : Any, optional
            ``[n, n]`` delay matrix (ns). Defaults to zeros.
        labels : tuple[str, ...] | list[str] | None, optional
            Distinct labels of wired lines in axis order. A subset or
            permutation is allowed. The default is wiring order
            (``self.lines``). The label count must match ``beta.shape[0]``.

        Notes
        -----
        Traced JAX entries flow unchanged into :class:`CrosstalkMatrix` and
        therefore into the signal-program IR without concretization.
        """
        order = tuple(line.label for line in self._lines) if labels is None else tuple(labels)
        self._require_lines(order)
        n = len(order)
        # Plain nested lists/tuples are accepted; arrays and tracers already carry
        # a shape and pass through untouched. A list holding traced leaves is
        # stacked with jax.numpy so no tracer is ever concretised.
        beta, theta, delay = (_as_matrix(matrix) for matrix in (beta, theta, delay))
        # beta is required, so it is always shape-checked; theta and delay are
        # optional and validated only when provided.
        for name, matrix in (("beta", beta), ("theta", theta), ("delay", delay)):
            if matrix is None and name != "beta":
                continue
            if getattr(matrix, "shape", None) != (n, n):
                raise ValueError(
                    f"{name} matrix shape {getattr(matrix, 'shape', None)} does not match {n} drive lines"
                )

        any_traced = any(_is_traced(matrix) for matrix in (beta, theta, delay) if matrix is not None)
        xp = _select_array_module(any_traced)
        matrix_beta = xp.asarray(beta, dtype=float)
        matrix_theta = xp.zeros((n, n), dtype=float) if theta is None else xp.asarray(theta, dtype=float)
        matrix_delay = xp.zeros((n, n), dtype=float) if delay is None else xp.asarray(delay, dtype=float)
        diagonal = xp.eye(n, dtype=bool)
        matrix_beta = xp.where(diagonal, 1.0, matrix_beta)
        matrix_theta = xp.where(diagonal, 0.0, matrix_theta)
        matrix_delay = xp.where(diagonal, 0.0, matrix_delay)

        kept: list[SignalTransform] = []
        stages = []
        for transform in self._signal_chain:
            if isinstance(transform, (Crosstalk, CrosstalkMatrix)):
                stages.append((len(kept), transform))
            else:
                kept.append(transform)
        position = stages[0][0] if stages else len(kept)
        # Only inspect amplitudes when the choice could move a path across a transform.
        if stages and stages[-1][0] != position:
            position = next((i for i, stage in stages if _active_edges(stage)), position)
        kept.insert(position, CrosstalkMatrix(order, matrix_beta, matrix_theta, matrix_delay))
        self._signal_chain = kept

    def copy(self, device_map: dict[str, Any], coupling_map: dict[str, Any] | None = None) -> "ControlEquipment":
        """Return a structural copy with drive lines rebound to target maps.

        Parameters
        ----------
        device_map : dict[str, object]
            Device labels to copied devices.
        coupling_map : dict[str, object], optional
            Coupling labels to copied couplings.

        Coupling-target lines rebind via *coupling_map*, keyed by coupling
        label, and device-target lines rebind via *device_map*.
        """
        copied_lines = []
        for line in self._lines:
            if isinstance(line, CouplingDrive):
                if coupling_map is None or line.target_label not in coupling_map:
                    raise KeyError(
                        f"No coupling '{line.target_label}' in the target map for edge line '{line.label}'."
                    )
                copied_lines.append(line.copy(target=coupling_map[line.target_label]))
            else:
                copied_lines.append(
                    line.copy(target=None if line.device_label is None else device_map[line.device_label])
                )
        return type(self)(lines=copied_lines,
                          signal_chain=[transform.copy() for transform in self._signal_chain] or None)

    def to_dict(self) -> dict[str, Any]:
        """Serialize into a JSON-safe dictionary."""
        data: dict[str, Any] = {"lines": [line.to_dict() for line in self._lines]}
        if self._signal_chain:
            data["signal_chain"] = [transform.to_dict() for transform in self._signal_chain]
        return data

    @classmethod
    def from_dict(
        cls,
        d: dict[str, Any],
        dev_map: dict[str, Any],
        coupling_map: dict[str, Any] | None = None,
    ) -> "ControlEquipment":
        """Reconstruct from :meth:`to_dict` output and target maps.

        Parameters
        ----------
        d : dict
            Serialized equipment dictionary.
        dev_map : dict[str, object]
            Device labels to target objects.
        coupling_map : dict[str, object], optional
            Coupling labels to target objects.

        Each line's ``target_label`` is resolved against *dev_map* first,
        then *coupling_map*. Device and coupling labels are disjoint by Chip
        construction, so at most one map holds the label.
        """
        lines: list[BaseDrive] = []
        for line_dict in d.get("lines", []):
            target_label = line_dict.get("target_label")
            if target_label is None:
                target = None
            elif target_label in dev_map:
                target = dev_map[target_label]
            elif coupling_map is not None and target_label in coupling_map:
                target = coupling_map[target_label]
            else:
                raise KeyError(f"No device or coupling named '{target_label}' in the target maps.")
            lines.append(BaseDrive.from_dict(line_dict, target=target))

        signal_chain = [SignalTransform.from_dict(td) for td in d.get("signal_chain", [])]
        return cls(lines=lines, signal_chain=signal_chain or None)
