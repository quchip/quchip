"""Dressed-state analysis owned by :class:`quchip.chip.chip.Chip`.

``ChipAnalysis`` diagonalizes the lab-frame static Hamiltonian and assigns
bare-state labels to dressed eigenvectors by overlap maximization. It also
exposes derived quantities: dressed eigenenergies, transition frequencies,
dispersive shifts, and effective subspace Hamiltonians. All results cache
against a structural signature and refresh automatically when a device or
coupling parameter changes.

Dressing is always computed in the lab frame, so the frame selection never
changes dressed data.

References
----------
Gambetta, J., Blais, A., Schuster, D. I., Wallraff, A., Frunzio, L.,
    Majer, J., Devoret, M. H., Girvin, S. M., & Schoelkopf, R. J.
    Qubit-photon interactions in a cavity: Measurement-induced dephasing
    and number splitting. PRA 74, 042318 (2006).
Koch, J., Yu, T. M., Gambetta, J., Houck, A. A., Schuster, D. I., Majer,
    J., Blais, A., Devoret, M. H., Girvin, S. M., & Schoelkopf, R. J.
    Charge-insensitive qubit design derived from the Cooper pair box.
    PRA 76, 042319 (2007).
Blais, A., Grimsmo, A. L., Girvin, S. M., & Wallraff, A. Circuit quantum
    electrodynamics. Rev. Mod. Phys. 93, 025005 (2021), §IV on dispersive
    regime and dressed-state labeling.
"""

from __future__ import annotations

import itertools
import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, Mapping, Sequence

import jax.numpy as jnp
import jax.tree_util as jtu
import numpy as np

from quchip.algebra import Operator, OperatorAlgebra, State, algebra_context
from quchip.algebra.array import ArrayAlgebra, array_kernel, numbers_for
from quchip.engine.dressing import (
    native_eigensystem,
    DRESS_TRACING_ERROR,
    DressedResult,
    Labeling,
    reference_amplitudes,
    gauge_phases,
    labeled_eigensystem,
    materialize_dressed_result,
    ambiguous_assignment,
    warn_weak_assignment,
)
from quchip.chip.states import normalize_device_state_mapping
from quchip.devices.base import BaseDevice, validate_level_pair
from quchip.utils.jax_utils import concrete_array_module, contains_tracer, maybe_concrete_scalar
from quchip.utils.values import TracedKey, scoped_entry, scoped_hit
from quchip.utils.labeling import LabelKeyedDict, bare_label_from_mapping, resolve_label, top_components
from quchip.utils.stack import user_stacklevel
from quchip.utils.warning_categories import AccuracyWarning

if TYPE_CHECKING:
    from quchip.approximations import Approximation
    from quchip.chip.chip import Chip
    from quchip.control.drive import BaseDrive
    from quchip.engine.excitation import ExcitationStructure
    from quchip.engine.ir import EngineResult
    from quchip.engine.sectors import SectorModel


_CUTOFF_SPECTRUM_ERROR = (
    "The full dressed spectrum (chip.dress() and the methods built on it) is not available under an "
    "excitation cutoff, and this chip keeps only N <= {max_total}. Use calculations by label, such as chip.energy(), "
    "chip.freq(), chip.state() or chip.compact_state(), or chip.with_space(None) for the full product space."
)
# Perturbative orders as words, for the truncation advisory.
_ORDERS = {2: "second", 4: "fourth", 6: "sixth", 8: "eighth", 10: "tenth", 12: "twelfth"}


@dataclass(frozen=True)
class KerrMatrix:
    """Labeled dressed self-Kerr and cross-Kerr coefficients in GHz.

    ``labels`` follows chip device order, and ``values`` is a real symmetric
    square array. Diagonal entries are dressed anharmonicities, and
    off-diagonal entries are full-pull cross-Kerr shifts.

    Parameters
    ----------
    labels : tuple[str, ...]
        Device labels in chip order.
    values : array-like
        Real symmetric Kerr matrix in GHz.
    """

    labels: tuple[str, ...]
    values: Any

    def __post_init__(self) -> None:
        labels = tuple(self.labels)
        if not all(isinstance(label, str) for label in labels):
            raise TypeError("KerrMatrix labels must be strings.")
        if len(set(labels)) != len(labels):
            raise ValueError(f"KerrMatrix labels must be unique, got {labels!r}.")

        values = jnp.asarray(self.values)
        expected_shape = (len(labels), len(labels))
        if values.shape != expected_shape:
            raise ValueError(f"KerrMatrix values shape must be {expected_shape}, got {values.shape}.")
        if jnp.iscomplexobj(values):
            raise ValueError("KerrMatrix values must be real.")
        symmetric = maybe_concrete_scalar(
            jnp.allclose(values, values.T, rtol=0.0, atol=0.0, equal_nan=True)
        )
        if symmetric is not None and not bool(symmetric):
            raise ValueError("KerrMatrix values must be symmetric.")

        object.__setattr__(self, "labels", labels)
        object.__setattr__(self, "values", values)

    def _index(self, device: str | BaseDevice) -> int:
        label = resolve_label(device)
        try:
            return self.labels.index(label)
        except ValueError:
            raise KeyError(f"Unknown KerrMatrix label {label!r}. Available labels: {self.labels}.") from None

    def __getitem__(self, key: tuple[str | BaseDevice, str | BaseDevice]) -> Any:
        """Return one coefficient by device object or label on each axis."""
        if not isinstance(key, tuple) or len(key) != 2:
            raise TypeError("KerrMatrix lookup requires two devices: matrix[a, b].")
        row, column = key
        return self.values[self._index(row), self._index(column)]


jtu.register_pytree_node(
    KerrMatrix,
    lambda matrix: ((matrix.values,), matrix.labels),
    lambda labels, children: KerrMatrix(labels=labels, values=children[0]),
)


def kerr_entry(
    index_a: int,
    index_b: int,
    *,
    dims: tuple[int, ...],
    eigenvalues: Any,
    labeling: Labeling,
) -> Any:
    """Read one self- or cross-Kerr coefficient from a captured labeled spectrum."""

    def energy(label: tuple[int, ...]) -> Any:
        eigen_index = labeling.indices[np.ravel_multi_index(label, dims)]
        values = jnp.asarray(eigenvalues) if contains_tracer(eigen_index) else eigenvalues
        return values[eigen_index]

    return _kerr_coefficient(index_a, index_b, dims, energy)


def _kerr_coefficient(
    index_a: int,
    index_b: int,
    dims: tuple[int, ...],
    energy: Callable[[tuple[int, ...]], Any],
) -> Any:
    """Read one self- or cross-Kerr coefficient through a labeled dressed-energy lookup."""
    n_devices = len(dims)
    if not 0 <= index_a < n_devices or not 0 <= index_b < n_devices:
        raise IndexError(f"Kerr matrix indices must be in [0, {n_devices}), got {(index_a, index_b)}.")

    def excited(*excitations: tuple[int, int]) -> Any:
        label = [0] * n_devices
        for index, level in excitations:
            label[index] = level
        return energy(tuple(label))

    e0 = excited()
    if index_a == index_b:
        if dims[index_a] < 3:
            return jnp.asarray(jnp.nan, dtype=jnp.real(jnp.asarray(e0)).dtype)
        return excited((index_a, 2)) - 2.0 * excited((index_a, 1)) + e0
    return excited((index_a, 1), (index_b, 1)) - excited((index_a, 1)) - excited((index_b, 1)) + e0


def _reported(entry: tuple[Any, list[str]], advise: bool) -> Any:
    """Return a cached static model. With ``advise``, warn once with each advisory it still holds."""
    model, advisories = entry
    while advise and advisories:
        warnings.warn(advisories.pop(0), AccuracyWarning, stacklevel=user_stacklevel())
    return model


class ChipAnalysis:
    """Dressed-state analysis, caching, and dressed-basis helpers.

    Every :class:`~quchip.chip.chip.Chip` owns one ``ChipAnalysis``, and the
    chip forwards common dressed quantities. The namespace gives the frozen
    static engine result through :meth:`engine_result` and keeps less-common
    analysis methods grouped.

    The statics run on the array kernel (:class:`~quchip.algebra.ArrayAlgebra`),
    for every backend of the chip. The backend of a call selects only the
    array type of the numbers that the call returns and the type of its kets.

    Caching: the chip has one statics cache, which holds numbers: the
    eigenvalues, the eigenvector matrix and the labels. Its key is a structural
    signature covering the ``state_version`` of every device and coupling. It
    does not hold the backend, so the backends of one chip share one
    diagonalization. Any change that increments a version invalidates the cache
    on the next access. The first calculation that uses a cached static model
    reports its approximation advisories once.

    Parameters
    ----------
    chip : Chip
        Chip whose static lab-frame Hamiltonian is analyzed under its approximation.
    """
    # The chip stores its `ChipAnalysis` as `chip.analysis`.

    def __init__(self, chip: "Chip") -> None:
        self._chip = chip
        self._weak_label_warned = False
        # One dressed result for each backend that asked, as (signature, result, backend). All are
        # views of the eigensystem in ``_array_cache``. The key None stands for the default backend.
        self._dressed_results: dict[int | None, tuple[Any, DressedResult, Any]] = {}
        # Cache entries are (key, trace scope, value); see quchip.utils.values.scoped_entry.
        # Static model values pair the model with the advisories that no query has reported yet.
        self._array_cache: tuple[Any, Any, tuple[Any, Any, Labeling]] | None = None
        # The eigensystem of ``_array_cache`` as JAX arrays, for a backend on JAX.
        self._array_view: tuple[Any, Any, Labeling] | None = None
        # The ports of the generated pairs of the port network, by the fingerprint of the network.
        self._pair_ports: tuple[Any, frozenset[str]] | None = None
        self._sector_cache: tuple[Any, Any, tuple[SectorModel | None, list[str]]] | None = None
        self._engine_result_cache: tuple[Any, Any, tuple[EngineResult, list[str]]] | None = None
        self._label_cache: tuple[Any, Any, Any] | None = None
        self._moves_cache: tuple[Any, Any, tuple[list[dict[int, int]], list[int | None]]] | None = None
        self._bare_labels_cache: tuple[
            tuple[tuple[int, ...], ...], dict[tuple[int, ...], int]
        ] | None = None
        self._bare_labels_signature: tuple[int, ...] | None = None

    def _analysis_signature(self) -> tuple[Any, ...]:
        """Hashable fingerprint covering every structural input to dressing.

        Retained effective terms and the port network enter because they add
        coherent terms to the dressed Hamiltonian. The backend does not enter,
        because the statics run on the array kernel. Every parameter of a
        device and of a coupling enters, also one defined with
        ``parameter(noise=True)``, because a device model can use any of its
        parameters in its Hamiltonian. An unbound parameter is keyed by a
        marker. Of the port values, only those of the ports that the network
        connects in a cascade or a feedback loop enter, since the static build
        reads no other port. Traced values are keyed by identity, so their
        results are reused only inside the trace that produced them.
        """
        from quchip.chip.chip import operator_cache_value
        from quchip.declarative.parameters import component_fingerprint

        chip = self._chip

        def scalar(value: Any) -> Any:
            concrete = maybe_concrete_scalar(value)
            return TracedKey(id(value)) if concrete is None else concrete

        def operator(value: Any) -> Any:
            try:
                return operator_cache_value(value)
            except ValueError:
                return TracedKey(id(value))

        def terms_key(terms: Any) -> Any:
            try:
                return terms.fingerprint()
            except ValueError:
                return TracedKey(id(terms))

        network = chip.port_network
        try:
            network_key: Any = None if network is None else network.fingerprint()
        except ValueError:
            network_key = TracedKey(id(network))
        paired: frozenset[str] = frozenset()
        if network is not None:
            if self._pair_ports is None or self._pair_ports[0] != network_key:
                pairs = network._compile().generated_pairs
                self._pair_ports = (network_key, frozenset(
                    label for downstream, upstream, _ in pairs for label in (downstream, upstream)))
            paired = self._pair_ports[1]
        return (
            chip.basis,
            chip.approximation,
            chip.space,
            tuple(component_fingerprint(device, traced=True) for device in chip.devices),
            tuple(
                (
                    f"{type(coupling).__module__}.{type(coupling).__qualname__}",
                    coupling.device_a_label,
                    coupling.device_b_label,
                    component_fingerprint(coupling, traced=True),
                )
                for coupling in chip.couplings
            ),
            tuple(terms_key(terms) for terms in chip.effective_terms),
            tuple(
                (
                    port.label,
                    tuple(port.resolve_targets(chip)),
                    tuple((name, scalar(value)) for name, value in port.parameter_values().items())
                    if port.label in paired else (),
                    operator(port.operator),
                )
                for port in chip.ports
            ),
            network_key,
        )

    def _call_algebra(self) -> OperatorAlgebra | None:
        """Return the backend that this call selects, or None for the default backend.

        It sets the array type of the returned numbers and the type of the
        kets. Asking for it loads no solver library.
        """
        from quchip.chip.chip import selected_algebra

        return selected_algebra(self._chip)

    def _ket_algebra(self) -> OperatorAlgebra:
        """Return the algebra that builds the kets and operators of this call."""
        from quchip.chip.chip import default_solver

        algebra = self._call_algebra()
        return default_solver() if algebra is None else algebra

    def engine_result(self, *, _local_resolution: Any | None = None, _advise: bool = True) -> EngineResult:
        """Return the resolved static lab-frame engine result used by analysis.

        The array kernel builds the result, whatever the backend of the chip.
        """
        from quchip.engine.assembly import build_static_analysis_result, resolution_on

        self._require_full_space()
        signature = self._analysis_signature()
        cache = self._engine_result_cache
        if scoped_hit(cache, signature):
            return _reported(cache[2], _advise)

        advisories: list[str] = []
        kernel = array_kernel()
        with algebra_context(kernel):
            result = build_static_analysis_result(
                self._chip,
                approximation=self._chip.approximation,
                _local_resolution=None if _local_resolution is None else resolution_on(_local_resolution, kernel),
                _advisories=advisories,
            )
        self._engine_result_cache = scoped_entry(signature, (result, advisories), traced=result._contains_tracer())
        return _reported((result, advisories), _advise)

    def _semantic_amplitudes(self, eigenvectors: Any, engine_result: EngineResult) -> Any:
        context = engine_result._dressing_context
        assert context is not None, "a resolved analysis captures its dressing reference"
        return reference_amplitudes(context.reference, eigenvectors)

    def canonical_bare_labels(self) -> tuple[tuple[int, ...], ...]:
        """Product energy-level labels in chip order."""
        return self._bare_labels_with_index()[0]

    def _semantic_dims(self) -> tuple[int, ...]:
        """Per-device energy-level dimensions exposed by this chip."""
        return tuple(
            device.resolved_dimension(self._chip.basis)
            for device in self._chip.devices
        )

    def _bare_labels_with_index(
        self,
    ) -> tuple[tuple[tuple[int, ...], ...], dict[tuple[int, ...], int]]:
        """Cached ``(level_labels, label → index)`` pair, keyed on semantic dimensions."""
        sig = self._semantic_dims()
        if self._bare_labels_cache is None or self._bare_labels_signature != sig:
            labels = tuple(itertools.product(*(range(d) for d in sig)))
            index_map = {label: idx for idx, label in enumerate(labels)}
            self._bare_labels_cache = (labels, index_map)
            self._bare_labels_signature = sig
        return self._bare_labels_cache

    def _state_label_from_mapping(
        self,
        device_states: Mapping[str | BaseDevice, int] | str | None = None,
        /,
        **device_state_kwargs: int,
    ) -> tuple[int, ...]:
        """Normalize a state mapping or shorthand into a validated chip-ordered label;
        unspecified devices default to level zero."""
        resolved = normalize_device_state_mapping(self._chip, device_states, device_state_kwargs)
        return self._label_from_resolved(resolved)

    def _label_from_resolved(self, resolved: Mapping[str, int]) -> tuple[int, ...]:
        """Validate integer types (excluding bool), nonnegative semantic-level bounds
        and device names, then build the chip-ordered label with unspecified levels zero."""
        semantic_dims = dict(zip(self._device_labels(), self._semantic_dims()))
        for device_label, value in resolved.items():
            _, device = self._chip.resolve_device_index(device_label)
            if isinstance(value, bool):
                raise ValueError(f"Level index for '{device.label}' must be an integer, got bool: {value!r}")
            if not isinstance(value, int):
                raise TypeError(f"Expected integer level index for '{device.label}', got {type(value).__name__}")
            if value < 0:
                raise ValueError(f"Level index for '{device.label}' must be >= 0, got {value}")
            if value >= semantic_dims[device.label]:
                raise ValueError(
                    f"Level index {value} for '{device.label}' exceeds device dimension "
                    f"({semantic_dims[device.label]} semantic levels)"
                )
        return bare_label_from_mapping(self._device_labels(), resolved, {})

    def _label_from_plain_mapping(self, device_states: Mapping[Any, Any]) -> tuple[int, ...]:
        """Build a lookup label after validating device names only."""
        for device_label in device_states:
            self._chip.resolve_device_index(device_label)
        return bare_label_from_mapping(self._device_labels(), device_states, {})

    def _device_labels(self) -> tuple[str, ...]:
        """Chip device labels in tensor-product order."""
        return tuple(device.label for device in self._chip.devices)

    def _compute_array_labeled(
        self,
        engine_result: EngineResult | None = None,
    ) -> tuple[Any, Any, Labeling]:
        """Return the eigenvalues, the eigenvector matrix and the labeling of the full static model.

        The array kernel diagonalizes once for every backend of the chip. The
        arrays take the type of the call's backend. Traced results are reused
        only inside their trace.
        """
        self._require_full_space()
        signature = self._analysis_signature()
        if scoped_hit(self._array_cache, signature):
            return self._array_numbers(self._array_cache[2])

        if engine_result is None:
            engine_result = self.engine_result()
        elif not scoped_hit(self._engine_result_cache, signature):
            self._engine_result_cache = scoped_entry(
                signature, (engine_result, []), traced=engine_result._contains_tracer())
        result = labeled_eigensystem(engine_result)
        eigenvalues, vectors, labeling = result
        traced = contains_tracer((eigenvalues, vectors, labeling.indices, labeling.overlaps))
        self._array_cache = scoped_entry(signature, result, traced=traced)
        self._array_view = None
        return self._array_numbers(result)

    def _array_numbers(self, numbers: tuple[Any, Any, Labeling]) -> tuple[Any, Any, Labeling]:
        """Return the cached eigensystem in the array type of the call's backend."""
        algebra = self._call_algebra()
        if algebra is None or isinstance(algebra, ArrayAlgebra) or algebra.array_module is not jnp:
            return numbers
        if self._array_view is not None:
            return self._array_view
        eigenvalues, vectors, labeling = numbers
        view = (numbers_for(algebra, eigenvalues), numbers_for(algebra, vectors), labeling)
        # A traced eigensystem belongs to its trace, so only numbers are kept.
        if not contains_tracer((view[0], view[1], labeling.indices, labeling.overlaps)):
            self._array_view = view
        return view

    def _require_full_space(self) -> None:
        """Raise when an active excitation cutoff excludes full product-space analysis."""
        from quchip.cutoff import active_cutoff

        policy = active_cutoff(self._chip)
        if policy is not None:
            raise ValueError(_CUTOFF_SPECTRUM_ERROR.format(max_total=policy.max_total))

    def sector_model(self, *, _local_resolution: Any | None = None, _advise: bool = True) -> SectorModel | None:
        """Return the chip's block model, or ``None`` when it needs the full static eigensystem.

        Labeled dressed energies of a conserving chip come from the sector of
        each label. Under an active excitation cutoff, every chip uses the
        cutoff classes of :class:`~quchip.engine.sectors.SectorModel`. Results
        cache like the full eigensystem.
        """
        from quchip.engine.assembly import resolution_on, resolve_system
        from quchip.engine.excitation import excitation_structure, round_off_advisory
        from quchip.engine.routes import static_route
        from quchip.engine.sectors import SectorModel

        signature = self._analysis_signature()
        if scoped_hit(self._sector_cache, signature):
            return _reported(self._sector_cache[2], _advise)
        chip = self._chip
        kernel = array_kernel()
        advisories: list[str] = []
        model = None
        with algebra_context(kernel):
            resolution = (resolve_system(chip, kernel) if _local_resolution is None
                          else resolution_on(_local_resolution, kernel))
            structure = excitation_structure(chip, chip.approximation, resolution=resolution)
            if static_route(chip, structure).name == "sector_eigensystem":
                model = SectorModel(chip, resolution=resolution, advisories=advisories)
            elif (advisory := round_off_advisory(structure)) is not None:
                advisories.append(advisory)
        self._sector_cache = scoped_entry(signature, (model, advisories), traced=model is not None and model.traced)
        return _reported((model, advisories), _advise)

    def _is_bare_label(self, label: tuple[int, ...]) -> bool:
        """Return whether ``label`` gives every device a resolved level."""
        dims = self._semantic_dims()
        return len(label) == len(dims) and all(
            isinstance(level, (int, np.integer)) and not isinstance(level, (bool, np.bool_)) and 0 <= level < dim
            for level, dim in zip(label, dims)
        )

    def _sector_label(self, label: tuple[int, ...]) -> tuple[int, ...]:
        """Validate a bare label, and its total under an active cutoff, without enumerating the product basis."""
        from quchip.cutoff import active_cutoff

        if not self._is_bare_label(label):
            available = list(itertools.islice(itertools.product(*(range(d) for d in self._semantic_dims())), 10))
            raise KeyError(
                f"State label {label} is not a valid bare product-basis label. Available (first 10): {available}"
            )
        policy = active_cutoff(self._chip)
        if policy is not None and sum(label) > policy.max_total:
            raise ValueError(
                f"State label {tuple(label)} has total excitation {sum(label)}, outside the excitation cutoff "
                f"N <= {policy.max_total}. Raise max_total or use chip.with_space(None)."
            )
        return tuple(label)

    def _labeled_lookup(
        self, *, _local_resolution: Any | None = None, _advise: bool = True,
    ) -> Callable[[tuple[int, ...]], tuple[Any, Any, Any]]:
        """Return a map from a bare label to its dressed energy in GHz, assignment overlap and margin.

        A chip that conserves the total energy-level index diagonalizes only the
        sector of each requested label. Other chips diagonalize their complete
        static model once. With ``_advise``, the first label that mixes with
        states beyond the levels of a truncated device warns once for this
        lookup.
        """
        model = self.sector_model(_local_resolution=_local_resolution, _advise=_advise)
        entry: Callable[[tuple[int, ...]], tuple[Any, Any, Any]]
        if model is not None:
            bases = model.bases
            algebra = self._call_algebra()

            def sector_entry(label: tuple[int, ...]) -> tuple[Any, Any, Any]:
                label = self._sector_label(label)
                system = model.eigensystem(sum(label))
                row = system.space.row(label)
                # The block holds numbers. The energy takes the array type of the call's backend.
                energy = numbers_for(algebra, system.energy(label))
                return energy, system.labeling.overlaps[row], system.labeling.margins[row]

            entry = sector_entry
        else:
            engine_result = self.engine_result(_local_resolution=_local_resolution, _advise=_advise)
            bases = engine_result.bases
            eigenvalues, _, labeling = self._compute_array_labeled(engine_result)

            def full_entry(label: tuple[int, ...]) -> tuple[Any, Any, Any]:
                row = self._bare_label_index(label)
                energy = self._eigenvalue_of_label(label, precomputed=(eigenvalues, labeling))
                return energy, labeling.overlaps[row], labeling.margins[row]

            entry = full_entry
        check = self._truncation_check(bases) if _advise else None
        if check is None:
            return entry

        def checked_entry(label: tuple[int, ...]) -> tuple[Any, Any, Any]:
            nonlocal check
            result = entry(label)
            if check is not None and (message := check(tuple(label))) is not None:
                check = None
                warnings.warn(message, AccuracyWarning, stacklevel=user_stacklevel())
            return result

        return checked_entry

    def _truncation_check(self, bases: Mapping[str, Any]) -> Callable[[tuple[int, ...]], str | None] | None:
        """Return a check for labels that mix with states beyond the levels of a truncated device.

        The check is an advisory for nondegenerate, dispersive couplings. For
        single-excitation exchange, a shortest path of ``k`` interaction steps
        from a label to a bare state gives the earliest possible correction to
        the dressed energy of the label, at order ``2k`` in the couplings.
        Cancellations can remove it. A support graph estimates these paths:
        two devices are one step apart when a static term that the
        approximation keeps can move an excitation between them. To fill the
        first missing level of a truncated device, a path takes excitations
        from the label, each at the cost of its distance to the device.
        Without RWA, a kept term can also create an excitation. That step is
        first order in the couplings, but its energy denominator holds a sum
        of frequencies, so the check gives it an empirical cost of two. The
        check warns when the cheapest path costs at most two, the order of
        Lamb and dispersive shifts and of ZZ through a bus, or at most the
        largest distance between two excited devices of the label, the order
        at which they first interact. The message gives the order of that
        path. The check does not test the native basis of a device, such as a
        charge range. It reads only operator structure, so it is safe at
        trace time. It returns ``None`` when no device can warn.
        """
        from quchip.engine.excitation import keeps_zero_total_only

        chip = self._chip
        names = self._device_labels()
        dims = self._semantic_dims()
        truncated = []
        for index, device in enumerate(chip.devices):
            try:
                boundary = device.truncation_boundary()
            except NotImplementedError:
                boundary = None
            if boundary is not None:
                truncated.append(index)
        if not truncated:
            return None
        # Without terms that create excitations, the label holds every excitation that a missing level needs.
        creates = not keeps_zero_total_only(chip.approximation) or bool(chip.effective_terms) \
            or chip.port_network is not None
        moves: tuple[list[dict[int, int]], list[int | None]] | None = None

        def structure() -> tuple[list[dict[int, int]], list[int | None]]:
            nonlocal moves
            if moves is None:
                signature = self._analysis_signature()
                if not scoped_hit(self._moves_cache, signature):
                    with algebra_context(array_kernel()):
                        found = self._excitation_moves(bases)
                    self._moves_cache = scoped_entry(signature, found, traced=False)
                moves = self._moves_cache[2]
            return moves

        def check(label: tuple[int, ...]) -> str | None:
            excited = [index for index, level in enumerate(label) if level]
            causes: list[str] = []
            fixes: list[str] = []
            for index in truncated:
                need = dims[index] - int(label[index])
                if not creates and sum(int(label[other]) for other in excited if other != index) < need:
                    continue
                distances, created = structure()
                limit = max([2, *(distances[first].get(second, 0) for first in excited for second in excited)])
                # The cost and the number of steps of each excitation that can reach the device, cheapest first.
                cost = created[index]
                units = sorted([
                    *((distances[index][other],) * 2 for other in excited if other != index
                      and other in distances[index] for _ in range(int(label[other]))),
                    *([] if cost is None else [(cost, cost - 1)] * (need + limit)),
                ])
                spent = list(itertools.accumulate(step for step, _ in units))
                if len(units) < need or spent[need - 1] > limit:
                    continue
                order = 2 * sum(steps for _, steps in units[:need])
                reach = int(label[index]) + sum(1 for total in spent if total <= limit)
                shown = {names[other]: int(level) for other, level in enumerate(label) if level}
                causes.append(
                    f"Virtual paths through level {dims[index]} of {names[index]!r} can shift the dressed energy "
                    f"of {shown} at about {_ORDERS.get(order, f'{order}th')} order, but {names[index]!r} keeps "
                    f"{dims[index]} levels."
                )
                fixes.append(f"Set levels={reach + 1} or more on {names[index]!r}.")
            if not causes:
                return None
            return f"{' '.join(causes)} {' '.join(fixes)}"

        return check

    def _excitation_moves(self, bases: Mapping[str, Any]) -> tuple[list[dict[int, int]], list[int | None]]:
        """Return the step distances between devices and the cost of a created excitation on each device.

        ``distances[d][x]`` counts the steps between devices ``x`` and ``d``.
        A static term links each pair of its devices when the approximation
        can keep a band of it that leaves the total excitation number
        unchanged, and a generated port pair links the devices of its two
        ports in the same way. A term or pair that can keep a band that
        changes the total creates excitations on its devices. ``created[d]``
        is the cost of such an excitation on ``d``: two for its creation, plus
        its distance to ``d``. The bands come from the total changes of each
        term, so a term that adds a diagonal part to bands that change the
        total also links its devices. A term with unknown changes links and
        creates.
        """
        from quchip.declarative.expr import is_energy_diagonal
        from quchip.engine.assembly import interaction_contributions
        from quchip.engine.excitation import authored_excitation_changes, keeps_zero_total_only

        chip = self._chip
        position = {name: index for index, name in enumerate(self._device_labels())}
        supports: list[set[int]] = []
        sources: set[int] = set()

        def add(labels: Sequence[str], changes: frozenset[int] | set[int] | None, filtered: bool) -> None:
            # An approximation that keeps only zero totals removes every band that changes the total.
            support = {position[label] for label in labels}
            if changes is None or 0 in changes:
                supports.append(support)
            if not filtered and (changes is None or any(changes)):
                sources.update(support)

        for term in interaction_contributions(chip):
            expression = term.expression()
            if not is_energy_diagonal(expression, bases):
                add(term.labels, authored_excitation_changes(expression, term.labels, chip.backend, bases),
                    not term.retained and keeps_zero_total_only(chip.approximation))
        network = chip.port_network
        if network is not None:
            pairs = network._active_generated_pairs()
            ports = {port.label: port for port in network.ports}
            port_changes = {}
            for label in {label for downstream, upstream, _ in pairs for label in (downstream, upstream)}:
                ((channel, _paths),) = ports[label]._collapse_channels_with_paths(chip)
                port_changes[label] = authored_excitation_changes(
                    channel.operator, ports[label].resolve_targets(chip), chip.backend, bases)
            for downstream, upstream, _ in pairs:
                # A generated pair L_down^dagger L_up changes the total by up - down.
                up, down = port_changes[upstream], port_changes[downstream]
                add((*ports[downstream].resolve_targets(chip), *ports[upstream].resolve_targets(chip)),
                    None if up is None or down is None else {u - d for u in up for d in down}, False)
        neighbors: list[set[int]] = [set() for _ in position]
        for support in supports:
            for index in support:
                neighbors[index] |= support - {index}
        distances: list[dict[int, int]] = []
        for start in range(len(neighbors)):
            found, frontier = {start: 0}, [start]
            while frontier:
                following = []
                for index in frontier:
                    for other in neighbors[index]:
                        if other not in found:
                            found[other] = found[index] + 1
                            following.append(other)
                frontier = following
            distances.append(found)
        created = [min((2 + found[source] for source in sources if source in found), default=None)
                   for found in distances]
        return distances, created

    def _energy_lookup(self) -> Callable[[tuple[int, ...]], Any]:
        """Return a map from a bare label to its dressed energy in GHz."""
        lookup = self._labeled_lookup()
        return lambda label: lookup(label)[0]

    def _dressed_dimension(self, total: int) -> int:
        """Return the largest matrix that dressed calculations up to total level index ``total`` diagonalize.

        Parameters
        ----------
        total : int
            Largest total energy-level index of the requested labels.
        """
        model = self.sector_model()
        return self._chip.total_dim if model is None else model.structure.largest_block(total)

    def label_ket(self, label: tuple[int, ...], approximation: "Approximation") -> Any | None:
        """Return the lab-frame eigenstate assigned to ``label`` for ``approximation``.

        The ket uses solver coordinates and has real, nonnegative overlap on
        the bare product of ``label``. A block model takes the ket from the
        block of the label's total. Without a cutoff, such a model conserves
        the total energy-level index, so the all-ground label needs no
        eigensystem: its bare product is the only state with total level 0,
        and ``None`` means that bare product. Results cache against
        the analysis signature, ``approximation`` and ``label``; traced ones only
        inside their trace. A traced ket is differentiated by first-order
        perturbation theory over the same eigensystem, masking gaps at the
        tolerance of :func:`~quchip.engine.basis._differentiable_eigenpairs`.

        Parameters
        ----------
        label : tuple[int, ...]
            Energy-level index of each device, in chip order.
        approximation : Approximation
            Approximation of the static Hamiltonian.
        """
        from quchip.cutoff import active_cutoff
        from quchip.engine.assembly import analysis_matrix_ghz, build_static_analysis_result
        from quchip.engine.basis import differentiable_eigenvector
        from quchip.engine.excitation import excitation_structure
        from quchip.engine.states import block_model

        key = (self._analysis_signature(), approximation, label)
        algebra = self._call_algebra()
        # The cache holds numbers, and each call takes them in the array type of its backend.
        if scoped_hit(self._label_cache, key):
            cached = self._label_cache[2]
            # None stands for the bare product of the all-ground label and passes unchanged.
            return None if cached is None else numbers_for(algebra, cached)
        chip = self._chip
        kernel = array_kernel()
        # Reuse dressed analysis only when it describes the solve's approximation.
        # The solve's own snapshot reports the advisories of that approximation.
        same_approximation = approximation == chip.approximation
        model = None
        with algebra_context(kernel):
            if any(label) or active_cutoff(chip) is not None:
                model = block_model(chip, approximation)
            elif (self.sector_model(_advise=False) is not None if same_approximation
                  else excitation_structure(chip, approximation).conserves):
                self._label_cache = scoped_entry(key, None, traced=False)
                return None
            if model is not None:
                ket = self._sector_column(model, label)
                self._label_cache = scoped_entry(key, ket, traced=contains_tracer(ket))
                return numbers_for(algebra, ket)
            static = (
                self.engine_result(_advise=False) if same_approximation
                else build_static_analysis_result(chip, approximation=approximation, _advisories=[])
            )
            # A residual test cannot prove that a bare product is an eigenstate near a degeneracy, so the label
            # always takes its assigned eigenvector, as chip.state() does.
            values, vectors, labeling = (
                self._compute_array_labeled(static) if same_approximation else labeled_eigensystem(static)
            )
        xp = concrete_array_module(vectors, labeling.indices)
        position = self._bare_label_index(label)
        index = labeling.indices[position]
        warn_weak_assignment(self, label, labeling.overlaps[position])
        column = xp.asarray(vectors)[:, index]
        if static._contains_tracer():
            # JAX's eigh derivative can be NaN at an unrelated exact tie.
            matrix = jnp.asarray(analysis_matrix_ghz(static))
            column = differentiable_eigenvector(matrix, values[index], values, vectors, column)
            # That derivative transports the phase. The gauge restores the derivative of the anchor's phase.
            # Rolling the rows puts the label's own amplitude first, where the gauge anchors.
            amplitudes = jnp.roll(self._semantic_amplitudes(column[:, None], static), -position, axis=0)
            column = column * gauge_phases(amplitudes, jnp.zeros(1, dtype=int))[0]
        self._label_cache = scoped_entry(key, column, traced=contains_tracer(column))
        return numbers_for(algebra, column)

    def label_energy(self, label: tuple[int, ...], approximation: "Approximation") -> Any:
        """Return the energy in GHz of the eigenstate that :meth:`label_ket` assigns to ``label``.

        Parameters
        ----------
        label : tuple[int, ...]
            Energy-level index of each device, in chip order.
        approximation : Approximation
            Approximation of the static Hamiltonian.
        """
        from quchip.engine.assembly import build_static_analysis_result
        from quchip.engine.states import block_model

        chip = self._chip
        algebra = self._call_algebra()
        with algebra_context(array_kernel()):
            model = block_model(chip, approximation)
            if model is not None:
                return numbers_for(algebra, model.eigensystem(sum(label)).energy(tuple(label)))
            if approximation == chip.approximation:
                values, _, labeling = self._compute_array_labeled(self.engine_result(_advise=False))
            else:
                static = build_static_analysis_result(chip, approximation=approximation, _advisories=[])
                values, _, labeling = labeled_eigensystem(static)
        return numbers_for(algebra, self._eigenvalue_of_label(label, precomputed=(values, labeling)))

    def _bare_label_index(self, label: tuple[int, ...]) -> int:
        """Position of ``label`` in canonical bare-label order (Python int)."""
        bare_labels, index_map = self._bare_labels_with_index()
        try:
            return index_map[label]
        except KeyError:
            available = list(bare_labels)[:10]
            raise KeyError(
                f"State label {label} is not a valid bare product-basis label. Available (first 10): {available}"
            ) from None

    @staticmethod
    def _array_labeled_concrete(kernel_labeling: Labeling) -> bool:
        """Check array labeling for tracers without computing lazy eigenstates."""
        return not contains_tracer((kernel_labeling.indices, kernel_labeling.overlaps))

    def _eigenvalue_of_label(
        self,
        label: tuple[int, ...],
        *,
        precomputed: tuple[Any, Any] | None = None,
    ) -> Any:
        """Gather the assigned eigenvalue without concretizing traced indices;
        accept precomputed arrays to share one eigensolve."""
        bare_idx = self._bare_label_index(label)
        if precomputed is None:
            eigenvalues, _, kernel_labeling = self._compute_array_labeled()
        else:
            eigenvalues, kernel_labeling = precomputed
        index = kernel_labeling.indices[bare_idx]
        if contains_tracer(index) and not contains_tracer(eigenvalues):
            import jax.numpy as jnp

            return jnp.asarray(eigenvalues)[index]
        return eigenvalues[index]

    def dress(
        self,
        *,
        overlap_threshold: float = 0.5,
        force: bool = False,
        labeling: str = "DE",
    ) -> DressedResult:
        """Diagonalize the lab-frame Hamiltonian and assign bare-state labels.

        Dressing keeps network-generated Hamiltonian terms, so the assigned eigenstates match the
        solver Hamiltonian and degenerate cascaded modes dress into superpositions. The assignment
        uses the ``label_eigensystem`` kernel (:mod:`quchip.engine.dressing`) with
        ``assign_rowwise_greedy``, i.e. confidence-ordered row-greedy matching as a pure
        ``lax.scan``. Its cost is ``O(D**2)`` in the Hilbert dimension, versus ``O(D**3)`` for the
        global variant.

        The result is identical to ``assign_global_greedy`` in the dispersive or weak-hybridization
        regime. It can differ only on strongly hybridized chips, where the assignment is already
        approximate and the labels are flagged. Bare labels whose best match is below
        ``overlap_threshold`` are flagged in :attr:`DressedResult.hybridized_labels` and trigger a
        user warning.

        :class:`DressedResult` is the eager result, built as dicts. Building
        it makes the assignment indices concrete and is not traceable. In
        ``jax.jit``/``grad``/``vmap``, call :meth:`energy`, :meth:`freq`,
        :meth:`dispersive_shift`, or :meth:`state`, which go directly through
        the array kernel.

        Parameters
        ----------
        overlap_threshold : float
            Confidence cutoff for the greedy assignment.
        force : bool
            Force a new calculation even if the signature matches.
        labeling : str
            Currently only ``"DE"`` is implemented.

        Returns
        -------
        DressedResult
            Cached result. Callers that modify it do so at their own risk.
        """
        if labeling != "DE":
            raise ValueError(f"Unsupported labeling {labeling!r}. Only 'DE' is implemented.")

        from quchip.chip.chip import unselected_solver

        signature = self._analysis_signature()
        algebra = self._call_algebra()
        cached = self._dressed_view(signature, algebra)
        if (
            not force
            and cached is not None
            and cached.labeling == labeling
            and cached.overlap_threshold == float(overlap_threshold)
        ):
            return cached

        eigenvalues, eigenvector_matrix, kernel_labeling = self._compute_array_labeled()
        # The numbers and the kets of the result are those of this call's backend, also when the kets are
        # first read later. Another backend of the same chip gets its own result from the same diagonalization.
        eigensystem = native_eigensystem(
            eigenvalues, eigenvector_matrix, self.engine_result(_advise=False).dims, algebra, unselected_solver)
        result = materialize_dressed_result(
            eigensystem.eigenvalues,
            eigensystem.eigenvector_matrix,
            eigensystem,
            kernel_labeling,
            overlap_threshold=float(overlap_threshold),
            labeling=labeling,
            warning_stacklevel=3,
        )
        if any(entry[0] != signature for entry in self._dressed_results.values()):
            self._dressed_results.clear()
        self._dressed_results[None if algebra is None else id(algebra)] = (signature, result, algebra)
        return result

    def _dressed_view(self, signature: Any, algebra: OperatorAlgebra | None) -> DressedResult | None:
        """Return the dressed result that one backend holds for ``signature``, or None."""
        entry = self._dressed_results.get(None if algebra is None else id(algebra))
        if entry is None or entry[0] != signature or entry[2] is not algebra:
            return None
        return entry[1]

    def ensure_dressed(self) -> DressedResult:
        """Return the cached dressed result, and compute it when the chip changed.

        A call inside a JAX trace raises ``RuntimeError``, because the result
        needs concrete labels.
        """
        _, _, kernel_labeling = self._compute_array_labeled()
        if not self._array_labeled_concrete(kernel_labeling):
            raise RuntimeError(DRESS_TRACING_ERROR)
        cached = self._dressed_view(self._analysis_signature(), self._call_algebra())
        return self.dress() if cached is None else cached

    @property
    def is_dressed(self) -> bool:
        """True if a cached dressed result is present and consistent."""
        return bool(self._dressed_results)

    def energy(
        self,
        device_states: Mapping[str | BaseDevice, int] | None = None,
        /,
        **device_state_kwargs: int,
    ) -> Any:
        """Dressed eigenvalue (GHz) for the given bare-state label.

        Unspecified devices default to level 0. The method goes through the
        :func:`quchip.engine.dressing.label_eigensystem` array kernel, so it is
        safe in ``jax.jit``/``grad``/``vmap``, and gradients flow through
        ``eigenvalues[labeling.indices[bare_idx]]`` to all traced chip
        parameters.

        Parameters
        ----------
        device_states : mapping or None, default=None
            Bare product-state levels. Unspecified devices use level zero.
        **device_state_kwargs : int
            Per-device energy levels keyed by label.
        """
        resolved = normalize_device_state_mapping(self._chip, device_states, device_state_kwargs)
        label_t = self._label_from_plain_mapping(resolved)
        return self._energy_lookup()(label_t)

    def dressed_spectrum(self) -> Any:
        """Raw sorted eigenvalue array of the dressed Hamiltonian (GHz)."""
        return self.ensure_dressed().eigenvalues

    def _dressed_state(self, **device_states: int) -> Any:
        """Gather the assigned eigenvector column under tracing; eagerly use the dressed result.

        A conserving chip, or a chip with an excitation cutoff, takes the column
        from the block of the label's total level.
        """
        label_t = self._label_from_plain_mapping(device_states)
        model = self.sector_model()
        if model is not None:
            return self._sector_state(model, self._sector_label(label_t))
        engine = self.engine_result()
        _, eigenvector_matrix, kernel_labeling = self._compute_array_labeled(engine)
        if contains_tracer((eigenvector_matrix, kernel_labeling.indices)):
            bare_idx = self._bare_label_index(label_t)
            column = jnp.asarray(eigenvector_matrix)[:, kernel_labeling.indices[bare_idx]]
            dims = list(engine.dims)
            return self._ket_algebra().from_array(column.reshape(-1, 1), dims=[dims, [1] * len(dims)])

        dressed = self.ensure_dressed()
        try:
            eigen_idx = dressed.state_map[label_t]
        except KeyError:
            available = list(dressed.state_map.keys())[:10]
            raise KeyError(
                f"State label {label_t} not found in state map. Available (first 10): {available}"
            ) from None
        warn_weak_assignment(self, label_t, dressed.assignment_overlaps[label_t])
        return dressed.eigenstates[eigen_idx]

    def _sector_state(self, model: SectorModel, label: tuple[int, ...]) -> Any:
        """Return the dressed state of ``label`` from the block of its total, in solver coordinates.

        Under an excitation cutoff, the ket is the assigned eigenvector of the
        truncated static model and is zero on every label outside the cutoff.
        """
        algebra = self._ket_algebra()
        column = numbers_for(algebra, self._sector_column(model, label))
        dims = list(model.dims)
        return algebra.from_array(column.reshape(-1, 1), dims=[dims, [1] * len(dims)])

    def _sector_column(self, model: SectorModel, label: tuple[int, ...]) -> Any:
        """Return the amplitudes of the dressed state of ``label`` in solver coordinates, as numbers."""
        system = model.eigensystem(sum(label))
        row = system.space.row(label)
        warn_weak_assignment(self, label, system.labeling.overlaps[row])
        vectors = system.eigenvectors
        xp = jnp if contains_tracer((vectors, system.labeling.indices)) else np
        return model.embed(system.space.totals, xp.asarray(vectors)[:, system.labeling.indices[row]])

    def dressed_frequencies(self, *, _local_resolution: Any | None = None, _advise: bool = True) -> dict[str, Any]:
        """Per-device dressed 0 → 1 transition frequencies (GHz)."""
        lookup = self._labeled_lookup(_local_resolution=_local_resolution, _advise=_advise)
        ground = (0,) * len(self._chip.devices)
        ground_energy = lookup(ground)[0]
        frequencies: dict[str, Any] = {}
        for index, device in enumerate(self._chip.devices):
            excited = list(ground)
            excited[index] = 1
            frequencies[device.label] = lookup(tuple(excited))[0] - ground_energy
        return frequencies

    def unreliable_references(self, *, _local_resolution: Any | None = None) -> list[tuple[str, str]]:
        """Name each dressed ``0 -> 1`` reference whose label assignment is unreliable, with its overlap and margin.

        A device with an explicit ``reference_freq`` needs no assignment. The
        ground state comes first when its own assignment is unreliable.
        """
        devices = self._chip.devices
        if all(device.reference_freq is not None for device in devices):
            return []
        lookup = self._labeled_lookup(_local_resolution=_local_resolution, _advise=False)
        ground = (0,) * len(devices)
        notes = []
        if (unreliable := ambiguous_assignment(*lookup(ground)[1:])) is not None:
            notes.append(("the ground state", unreliable))
        for index, device in enumerate(devices):
            excited = ground[:index] + (1,) + ground[index + 1:]
            if device.reference_freq is None and (unreliable := ambiguous_assignment(*lookup(excited)[1:])):
                notes.append((repr(device.label), unreliable))
        return notes

    def dressed_index(
        self,
        device_states: Mapping[str | BaseDevice, int] | None = None,
        /,
        **device_state_kwargs: int,
    ) -> int | None:
        """Return the dressed index assigned to a bare label.

        Parameters
        ----------
        device_states : mapping or None, default=None
            Bare product-state levels. Unspecified devices use level zero.
        **device_state_kwargs : int
            Per-device energy levels keyed by label.
        """
        label = self._state_label_from_mapping(device_states, **device_state_kwargs)
        return self.ensure_dressed().state_map.get(label)

    def bare_label(self, dressed_index: int) -> tuple[int, ...]:
        """Return the bare label assigned to a dressed index.

        Parameters
        ----------
        dressed_index : int
            Index in ascending order of dressed energy.
        """
        if isinstance(dressed_index, bool) or not isinstance(dressed_index, int):
            raise TypeError(f"dressed_index must be an integer, got {type(dressed_index).__name__}")
        try:
            return self.ensure_dressed().bare_labels_by_dressed_index[dressed_index]
        except KeyError:
            raise ValueError(f"No bare-state label assigned to dressed index {dressed_index}") from None

    def operator_in_dressed_basis(
        self,
        device: str | BaseDevice,
        op: str | Any,
        *,
        truncate: int | None = None,
    ) -> Operator:
        """Transform a local operator into the dressed eigenbasis.

        Computes ``U† O_embedded U``, where ``U`` is the dressed eigenvector
        matrix in solver coordinates. Each column has a real, nonnegative
        amplitude on its assigned bare state, as in :meth:`state`. Inside an
        exactly degenerate eigenspace, the columns are the basis that LAPACK's
        Hermitian solver returns, with those phases, for a chip on every
        backend. That basis can depend on the LAPACK build. Optional
        truncation keeps the lowest ``truncate`` dressed levels.

        Parameters
        ----------
        device : str or BaseDevice
            Device whose local operator is embedded and transformed.
        op : str or Operator
            Operator name resolved from the device (e.g. ``"n"``, ``"a"``), or
            an operator already built in the local solver basis.
        truncate : int, optional
            Keep only the lowest ``truncate`` dressed levels of the result.
        """
        chip = self._chip
        backend = self._ket_algebra()
        dressed = self.ensure_dressed()
        from quchip.engine.observables import prepare_local_op
        from quchip.declarative.expr import materialize_expr

        idx, dev = chip.resolve_device_index(device)
        engine = self.engine_result()
        xp = backend.array_module
        U = xp.asarray(dressed.eigenvector_matrix, dtype=complex)
        local_op = (
            prepare_local_op(dev, op, engine.bases[dev.label], backend)
            if isinstance(op, str) else materialize_expr(op, backend)
        )
        embedded = backend.embed(local_op, idx, engine.dims)
        op_array = backend.array_module.asarray(backend.to_array(embedded), dtype=complex)
        transformed = xp.conj(U).T @ op_array @ U
        if truncate is not None:
            if truncate <= 0:
                raise ValueError(f"truncate must be positive, got {truncate}")
            transformed = transformed[:truncate, :truncate]
            dims = [[truncate], [truncate]]
        else:
            dims = [[transformed.shape[0]], [transformed.shape[1]]]
        return backend.from_array(transformed, dims=dims)

    def drive_matrix_elements(
        self,
        transition: str | BaseDevice | tuple[Mapping[str | BaseDevice, int], Mapping[str | BaseDevice, int]],
        *,
        drives: Sequence[str | "BaseDrive"] | None = None,
    ) -> LabelKeyedDict:
        """Return dressed matrix elements of wired drive operators.

        The matrix convention is ``m_j^{fi} = <f~|D_j|i~>``, with the final
        dressed state as row index and the initial dressed state as column
        index. Each dressed eigenvector is phase-fixed so that its overlap with
        the assigned bare state is real and nonnegative. Relative matrix
        elements between different conditioned transitions are therefore
        independent of the backend's eigenvector phases.

        Passing a device selects its dressed ground-to-first-excitation
        transition, with every other device in its ground state. Passing
        ``(initial, final)`` mappings selects an arbitrary transition.

        Each drive must expose exactly one local Hamiltonian channel. Without
        applying the signal chain, the method returns the physical matrix
        element of each control line's drive operator, for combination with
        defined signal-chain phasors. This weak-drive projection gives
        effective driven-Hamiltonian coefficients. See Magesan and Gambetta,
        Phys. Rev. A 101, 052308 (2020), DOI 10.1103/PhysRevA.101.052308.

        Parameters
        ----------
        transition : str, BaseDevice, or tuple[mapping, mapping]
            Device shorthand, or ``(initial, final)`` bare-state mappings.
            Unspecified devices in each mapping default to level zero.
        drives : sequence[str or BaseDrive], optional
            Wired control lines to evaluate. ``None`` evaluates every line.
            Original or rebound drive objects resolve by label.

        Returns
        -------
        LabelKeyedDict
            Mapping from drive label to backend-native scalar matrix elements,
            addressable by drive object or label. On a JAX-capable backend, the
            values stay JAX-traceable.

        Raises
        ------
        ValueError
            If no control equipment is attached, if a selected line is not a
            device-target drive, or if a drive exposes zero or multiple
            channels.
        KeyError
            If a requested drive label is not in the attached equipment.
        TypeError
            If ``transition`` is neither a device reference nor a pair of state
            mappings.

        Examples
        --------
        >>> from quchip import Chip, ChargeDrive, ControlEquipment, DuffingTransmon
        >>> q = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="q")
        >>> drive = ChargeDrive(q, label="xy")
        >>> chip = Chip([q], control_equipment=ControlEquipment([drive]))
        >>> elements = chip.drive_matrix_elements(q, drives=[drive])
        >>> abs(elements["xy"]) > 0
        True
        """
        equipment = self._chip.control_equipment
        if equipment is None:
            raise ValueError("drive_matrix_elements requires attached control equipment with wired drive lines")

        lines = equipment.lines
        by_label: dict[str, list[BaseDrive]] = {}
        for line in lines:
            by_label.setdefault(line.label, []).append(line)

        if drives is None:
            selected = lines
        else:
            selected = []
            available = [line.label for line in lines]
            for drive in drives:
                label = resolve_label(drive)
                matches = by_label.get(label, [])
                if not matches:
                    raise KeyError(f"No wired drive labeled '{label}'. Available drive lines: {available}")
                if len(matches) > 1:
                    raise ValueError(f"Drive label '{label}' is ambiguous across {len(matches)} wired lines")
                selected.append(matches[0])

        initial_label, final_label = self._transition_labels(transition)

        sectors = self.sector_model()
        algebra = self._call_algebra()
        kernel = array_kernel()
        jax_numbers = algebra is not None and algebra.array_module is jnp

        def module(*values: Any) -> Any:
            # Numbers stay on the host unless the call's backend is on JAX. Traced values use JAX.
            return jnp if jax_numbers or contains_tracer(values) else np

        if sectors is None:
            engine = self.engine_result()
            _, eigenvectors, labeling = self._compute_array_labeled(engine)
            U = module(eigenvectors).asarray(eigenvectors, dtype=complex)

        def phase_fixed_state(label: tuple[int, ...]) -> Any:
            if sectors is not None:
                system = sectors.eigensystem(sum(self._sector_label(label)))
                index = system.labeling.indices[system.space.row(label)]
                return module(system.eigenvectors, index).asarray(system.eigenvectors)[:, index]
            return U[:, labeling.indices[self._bare_label_index(label)]]

        initial = phase_fixed_state(initial_label)
        final = phase_fixed_state(final_label)

        elements = LabelKeyedDict()
        for drive in selected:
            from quchip.control.drive import CouplingDrive

            if isinstance(drive, CouplingDrive) or drive.device_label is None:
                raise ValueError(
                    f"Drive '{drive.label}' targets a coupling; dressed drive matrix elements "
                    "currently require a device-target line"
                )
            device_index, device = self._chip.resolve_device_index(drive.device_label)
            from quchip.control.signal import AnalyticSignal
            from quchip.declarative.signals import Constant
            from quchip.declarative.expr import split_dynamic_hamiltonian
            from quchip.engine.assembly import project_on_support, retained_operator_on_support

            with algebra_context(kernel):
                authored = drive.hamiltonian(
                    device,
                    AnalyticSignal(program=Constant(1.0 + 0.0j)),
                )
                channels = split_dynamic_hamiltonian(authored)
                if len(channels) != 1:
                    raise ValueError(
                        f"Drive '{drive.label}' must expose exactly one local Hamiltonian channel; "
                        f"got {len(channels)}."
                    )

                bases = sectors.bases if sectors is not None else engine.bases
                authored, support = retained_operator_on_support(
                    self._chip, channels[0][1], (device_index,), kernel, f"drive:{drive.label}", bases=bases,
                )
                if sectors is not None:
                    operator = sectors.local_operator(authored, support)
                    block = sectors.block(operator, support, sectors.class_of(sum(final_label)),
                                          sectors.class_of(sum(initial_label)))
                    xp = module(block, initial, final)
                    acted = xp.asarray(block) @ initial
                else:
                    local_operator = kernel.to_array(project_on_support(self._chip, authored, support, bases, kernel))
                    xp = module(local_operator, initial, final)
                    operator = xp.asarray(local_operator, dtype=complex)
                    local_dims = tuple(engine.dims[index] for index in support)
                    operator = operator.reshape(local_dims + local_dims)
                    rank = len(support)
                    initial_tensor = initial.reshape(engine.dims)
                    acted = xp.tensordot(operator, initial_tensor, axes=(tuple(range(rank, 2 * rank)), support))
                    acted = xp.moveaxis(acted, tuple(range(rank)), support).reshape(-1)
            elements[drive.label] = xp.vdot(final, acted)
        return elements

    def _transition_labels(self, transition: Any) -> tuple[tuple[int, ...], tuple[int, ...]]:
        """Return the initial and final bare labels of a device shorthand or an ``(initial, final)`` pair."""
        if isinstance(transition, (str, BaseDevice)):
            _, device = self._chip.resolve_device_index(transition)
            return self._state_label_from_mapping({}), self._state_label_from_mapping({device: 1})
        if (
            isinstance(transition, tuple)
            and len(transition) == 2
            and isinstance(transition[0], Mapping)
            and isinstance(transition[1], Mapping)
        ):
            return self._state_label_from_mapping(transition[0]), self._state_label_from_mapping(transition[1])
        raise TypeError(
            "transition must be a device reference or an (initial_mapping, final_mapping) pair"
        )

    def rotation_amplitude(
        self,
        transition: str | BaseDevice | tuple[Mapping[str | BaseDevice, int], Mapping[str | BaseDevice, int]],
        line: str | "BaseDrive",
        envelope: Any,
        angle: Any = np.pi,
    ) -> Any:
        """Return a first-guess amplitude that rotates a dressed transition by ``angle``.

        On resonance under ``RWA()``, in the two-level limit, a pulse whose
        envelope keeps one phase rotates the transition by
        ``θ = 2π |Σ_l m_l H_l(f)| |A a|``. Here ``m_l`` is the dressed matrix
        element of line ``l`` from :meth:`drive_matrix_elements`, ``H_l(f)``
        the complex transfer of the signal chain from the scheduled line to
        line ``l`` at the transition frequency ``f``, and ``A a`` the
        :meth:`~quchip.control.envelopes.Envelope.area` of the envelope at
        amplitude A. The method returns ``A = θ / (2π |Σ_l m_l H_l| |a|)``.
        On a line without transforms, ``H`` is 1 on that line alone. A gain
        scales ``H``, a delay turns its phase by ``2π f Δt``, and crosstalk
        adds the victim lines, so a delayed path and a direct path to one
        device add as phasors. Leakage to other levels, detuning,
        counter-rotating terms under ``Exact()``, a phase that changes during
        the pulse, and differential delays between interfering paths all
        change the rotation, so the value is a starting point for a
        calibration, not a calibrated gate.

        Parameters
        ----------
        transition : str, BaseDevice, or tuple[mapping, mapping]
            Transition as for :meth:`drive_matrix_elements`.
        line : str or BaseDrive
            Wired device-target line that plays the pulse.
        envelope : Envelope
            Pulse shape with an ``amplitude`` field. The field's present value is ignored.
        angle : scalar, default=pi
            Rotation angle in rad.

        Raises
        ------
        ValueError
            If a transform that acts on the pulse does not declare
            ``linear_time_invariant``, or if the combined matrix element or
            the area per unit amplitude is zero.
        TypeError
            If the envelope has no ``amplitude`` field.
        """
        label = resolve_label(line)
        if "amplitude" not in envelope.parameter_values():
            raise TypeError(f"{type(envelope).__name__} has no amplitude field to scale.")
        equipment = self._chip.control_equipment
        if equipment is None or not equipment.signal_chain:
            transfer: dict[str, Any] = {label: 1.0}
        else:
            initial, final = self._transition_labels(transition)
            energy = self._energy_lookup()
            transfer = equipment.tone_transfer(label, energy(final) - energy(initial))
        reached = [name for name, value in transfer.items()
                   if contains_tracer(value) or maybe_concrete_scalar(abs(value)) != 0.0]
        elements = self.drive_matrix_elements(transition, drives=reached)
        element = sum(elements[name] * transfer[name] for name in reached)
        unit = envelope.with_params({"amplitude": 1.0}).area()
        xp = jnp if contains_tracer((element, unit, angle)) else np
        strength = 2.0 * np.pi * xp.abs(element) * xp.abs(unit)
        # Paths that cancel leave only rounding, which counts as zero.
        scale = 2.0 * np.pi * sum(xp.abs(elements[name] * transfer[name]) for name in reached) * xp.abs(unit)
        margin = maybe_concrete_scalar(strength - 1e-12 * scale)
        if margin is not None and margin <= 0.0:
            raise ValueError(f"Line '{label}' cannot drive this transition: |Σ m H| |area| is zero.")
        return angle / strength

    def state_components(
        self,
        state: int | Mapping[str | BaseDevice, int] | None = None,
        /,
        *,
        n_components: int = 5,
        **device_state_kwargs: int,
    ) -> dict[tuple[int, ...], float]:
        """Leading bare-basis probabilities ``|⟨bare|dressed⟩|²`` of a dressed eigenstate.

        ``state`` can be an ``int`` (direct dressed index) or a mapping of
        ``{device: Fock}`` (dressed index resolved through label matching).

        Parameters
        ----------
        state : int, mapping, or None, default=None
            Dressed index or bare label. ``None`` uses keyword levels.
        n_components : int, default=5
            Maximum number of components returned.
        **device_state_kwargs : int
            Per-device energy levels keyed by label.
        """
        if n_components <= 0:
            raise ValueError(f"n_components must be positive, got {n_components}")
        dressed = self.ensure_dressed()
        if isinstance(state, int) and not isinstance(state, bool):
            dressed_idx: int = state
        else:
            if state is not None and not isinstance(state, Mapping):
                raise TypeError(f"state must be an int or mapping, got {type(state).__name__}")
            mapping = state if isinstance(state, Mapping) else None
            resolved_idx = self.dressed_index(mapping, **device_state_kwargs)
            if resolved_idx is None:
                label = self._state_label_from_mapping(mapping, **device_state_kwargs)
                raise ValueError(f"No dressed-state index assigned to bare label {label}")
            dressed_idx = resolved_idx

        if dressed_idx < 0 or dressed_idx >= len(dressed.eigenvalues):
            raise ValueError(f"dressed state index {dressed_idx} out of range for dimension {len(dressed.eigenvalues)}")

        amplitudes = self._semantic_amplitudes(dressed.eigenvector_matrix, self.engine_result())
        return top_components(amplitudes, dressed.bare_labels, dressed_idx, n_components)

    def dispersive_shift(self, device_a: str | BaseDevice, device_b: str | BaseDevice) -> float:
        """Dressed cross-Kerr shift (GHz): ``E(1,1) − E(1,0) − E(0,1) + E(0,0)``.

        Equivalent to the static ZZ interaction strength between the two
        devices, with all other devices grounded. See Blais et al., RMP 93,
        025005 (2021), §IV.C.

        Parameters
        ----------
        device_a, device_b : str or BaseDevice
            Devices whose cross-Kerr shift is evaluated.

        Examples
        --------
        >>> from quchip import DuffingTransmon, Capacitive, Chip
        >>> q0 = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="q0")
        >>> q1 = DuffingTransmon(freq=5.2, anharmonicity=-0.22, levels=3, label="q1")
        >>> chip = Chip([q0, q1], couplings=[Capacitive(q0, q1, g=0.02)])
        >>> zz = chip.dispersive_shift(q0, q1)  # residual ZZ in GHz
        """
        index_a, _ = self._chip.resolve_device_index(device_a)
        index_b, _ = self._chip.resolve_device_index(device_b)
        return _kerr_coefficient(index_a, index_b, self._semantic_dims(), self._energy_lookup())

    def excitation_structure(self) -> ExcitationStructure:
        """Return the excitation-number structure of the chip's static model.

        The record states whether the static model conserves the total
        excitation number ``N``, the isolated energy-level index summed over
        devices. It gives the changes of ``N`` of each coupling, retained term,
        generated port pair, port, drive and collapse channel under the chip's
        approximation, and the largest entry of each term that breaks
        conservation. :meth:`~quchip.engine.excitation.ExcitationStructure.largest_block`
        gives the largest matrix that dressed calculations diagonalize. Each call
        reads the chip as it is, and the record keeps no reference to it.

        Returns
        -------
        ExcitationStructure
            Complete record for the chip's approximation.

        Examples
        --------
        >>> from quchip import DuffingTransmon, Capacitive, Chip, RWA
        >>> q0 = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="q0")
        >>> q1 = DuffingTransmon(freq=5.2, anharmonicity=-0.22, levels=3, label="q1")
        >>> chip = Chip([q0, q1], couplings=[Capacitive(q0, q1, g=0.02)], approximation=RWA())
        >>> structure = chip.excitation_structure()
        >>> structure.conserves, structure.largest_block(2)
        (True, 3)
        """
        from quchip.engine.excitation import excitation_structure

        with algebra_context(array_kernel()):
            return excitation_structure(self._chip, self._chip.approximation, complete=True)

    def kerr_matrix(self) -> KerrMatrix:
        """Return the dressed self-Kerr and cross-Kerr matrix in GHz.

        Labels and axes follow chip device order. Diagonal entries are dressed
        anharmonicities, and are ``NaN`` when that device has fewer than three
        resolved levels. Off-diagonal entries use the full-pull
        ``E11 - E10 - E01 + E00`` convention.
        """
        energy = self._energy_lookup()
        dims = self._semantic_dims()
        n_devices = len(self._chip.devices)
        dtype = jnp.real(jnp.asarray(energy((0,) * n_devices))).dtype
        values = jnp.zeros((n_devices, n_devices), dtype=dtype)

        for row in range(n_devices):
            for column in range(row, n_devices):
                entry = jnp.real(_kerr_coefficient(row, column, dims, energy))
                values = values.at[row, column].set(entry)
                values = values.at[column, row].set(entry)

        return KerrMatrix(labels=self._device_labels(), values=values)

    def effective_subspace_hamiltonian(
        self,
        states: (
            list[Mapping[str | BaseDevice, int] | tuple[int, ...]]
            | tuple[Mapping[str | BaseDevice, int] | tuple[int, ...], ...]
        ),
    ) -> np.ndarray:
        """Effective Hamiltonian projected onto a labeled bare subspace.

        Returns a Hermitian matrix in the user-selected bare-state basis whose
        eigenvalues are exactly the dressed eigenenergies of the listed
        bare-label states. The truncated overlap block is Löwdin (``S^{-1/2}``)
        orthonormalized, the same des-Cloizeaux construction as
        :func:`quchip.analysis.effective_hamiltonian`. Hybridization with
        states *outside* the subspace therefore cannot leak absolute dressed
        energies into the off-diagonal elements. The method connects full-chip
        dressed physics to the low-dimensional effective models of dispersive
        gate design and state-transfer analysis.

        Parameters
        ----------
        states : sequence of mapping or tuple[int, ...]
            Bare-state labels spanning the subspace, each a
            ``{device: energy_level}`` mapping or a full chip-ordered level tuple.
        """
        # Every label of a sector has an assignment, so the sector route needs no dressed view.
        state_map = None if self.sector_model() is not None else self.ensure_dressed().state_map
        labels = []
        for state in states:
            label = state if isinstance(state, tuple) else self._state_label_from_mapping(state)
            if not (self._is_bare_label(label) if state_map is None else label in state_map):
                raise ValueError(f"No dressed-state assignment found for bare label {label}")
            labels.append(label)
        return np.asarray(self.effective_hamiltonian_on_basis(labels), dtype=complex)

    def effective_hamiltonian_on_basis(self, basis: Sequence[tuple[int, ...]]) -> Any:
        """Return the Löwdin-orthonormalized effective Hamiltonian on explicit bare states.

        This is the shared core of :func:`quchip.analysis.effective_hamiltonian`,
        :func:`quchip.analysis.effective_hamiltonian_between_states` and
        :meth:`effective_subspace_hamiltonian`. See
        :class:`quchip.analysis.EffectiveHamiltonianResult` for the construction.

        Parameters
        ----------
        basis : sequence of tuple of int
            Chip-ordered bare-level tuples that span the subspace.
        """
        from quchip.chip.sw import exact_subspace

        sectors = self.sector_model()
        if sectors is not None:
            # A conserving chip needs only the sectors that the requested states occupy.
            labels = [tuple(state) for state in basis]
            if not labels:
                raise ValueError("Effective subspace must contain at least one state.")
            invalid = [label for label in labels if not self._is_bare_label(label)]
            if invalid:
                raise ValueError(f"Effective subspace state {invalid[0]} is not a valid bare product-basis label.")
            eigenvalues, evecs, kept, dressed_idx = sectors.labeled_subspace(labels)
            return exact_subspace(eigenvalues, evecs, kept, dressed_idx).hamiltonian

        engine = self.engine_result()
        eigenvalues, evecs, labeling = self._compute_array_labeled(engine)
        evecs = self._semantic_amplitudes(evecs, engine)

        bare_idx_list = [int(np.ravel_multi_index(state, engine.dims)) for state in basis]
        if not bare_idx_list:
            raise ValueError("Effective subspace must contain at least one state.")
        dressed_idx = jnp.stack([labeling.indices[i] for i in bare_idx_list])

        return exact_subspace(eigenvalues, evecs, bare_idx_list, dressed_idx).hamiltonian

    def dressed_anharmonicity(self, device: str | BaseDevice) -> float:
        """Return the dressed anharmonicity in GHz.

        Parameters
        ----------
        device : str or BaseDevice
            Device label or object. All other devices are grounded.
        """
        index, _ = self._chip.resolve_device_index(device)
        return _kerr_coefficient(index, index, self._semantic_dims(), self._energy_lookup())

    def transition_frequency(
        self,
        target: str | BaseDevice,
        lower: int,
        upper: int,
        when: dict[str | BaseDevice, int] | None = None,
    ) -> Any:
        """Return one optionally conditioned dressed transition in GHz.

        Unspecified spectators are grounded. The target cannot appear in
        ``when``. Traceable under ``jit``/``grad``/``vmap``.

        Parameters
        ----------
        target : str or BaseDevice
            Device whose transition is measured.
        lower, upper : int
            Lower and upper local energy levels.
        when : dict or None, default=None
            Conditioning levels for spectator devices.
        """
        idx_target, target_device = self._chip.resolve_device_index(target)
        validate_level_pair(lower, upper, self._semantic_dims()[idx_target])

        conditioned = normalize_device_state_mapping(self._chip, when, {})
        if target_device.label in conditioned:
            raise ValueError(
                f"when may contain only spectators; target {target_device.label!r} was included."
            )

        lower_label = list(self._label_from_resolved(conditioned))
        upper_label = list(lower_label)
        lower_label[idx_target] = lower
        upper_label[idx_target] = upper

        lower_tuple = self._label_from_resolved(
            dict(zip(self._device_labels(), lower_label))
        )
        upper_tuple = self._label_from_resolved(
            dict(zip(self._device_labels(), upper_label))
        )

        lookup = self._labeled_lookup()
        energies = []
        for label in (lower_tuple, upper_tuple):
            energy, overlap, margin = lookup(label)
            unreliable = ambiguous_assignment(overlap, margin)
            if unreliable is not None:
                raise ValueError(
                    f"Dressed transition assignment is unreliable for bare label {label}: {unreliable}. "
                    "Inspect chip.dress().assignment_overlaps or choose a better-resolved model."
                )
            energies.append(energy)
        return energies[1] - energies[0]

    def freq(
        self,
        target: str | BaseDevice | None = None,
        when: dict[str | BaseDevice, int] | None = None,
    ) -> dict[str, Any] | Any:
        """All dressed 0→1 frequencies (GHz), or one conditional transition.

        Parameters
        ----------
        target : str or BaseDevice, optional
            Device whose 0→1 transition is returned. ``None`` returns the
            full ``{device_label: frequency}`` dict for every device.
        when : dict[str | BaseDevice, int], optional
            Spectator Fock indices held fixed while the transition is
            evaluated. Unlisted devices stay in their ground state.
        """
        if target is None:
            return self.dressed_frequencies()
        return self.transition_frequency(target, 0, 1, when=when)

    def frame_info(self) -> dict[str, Any]:
        """Per-device frame reference frequency ``ω_ref,i`` (GHz).

        Resolves the chip's current frame spec and returns a flat
        ``{device_label: ω_ref,i}`` dict. The assembler subtracts these
        concrete frequencies as ``-Σ_i ω_ref,i n̂_i``. The method thus shows
        what the solver will solve without running it.

        A chip without a frame reports, without a warning, the frame of a
        solve without pulses. That frame is the rotating frame. When a
        collapse or port operator of the chip does not fit it, it is the frame
        that ``"auto"`` plans, or the lab frame when that frame does not fit
        either. The plan of a sequence also weighs its pulse tones, so a solve with pulses
        can plan other frequencies, or use the lab frame when its plan does not
        fit. When a dressed ``0 -> 1`` reference has an unreliable label
        assignment, the method raises with the solve's error.

        Values are returned as the frame resolver produces them. They are
        concrete Python floats in ``"lab"``, ``"rotating"``, or scalar modes,
        and can be JAX tracers in ``dict`` mode when the user wired a traced
        reference frequency through. Traced values pass through unchanged to
        preserve differentiability.
        """
        # frame_info resolves the frame via the engine's own path
        # (`quchip.engine.frames.resolve_frame`). The assembler performs the
        # subtraction in `assembly._build_static_h0`.
        from quchip.engine.frames import choose_default_frame, resolve_for_operations, resolve_frame

        if self._chip.frame is not None:
            return dict(resolve_frame(self._chip, self._chip.frame).frequencies)

        # Collapse and port operators show whether a frame fits them only during assembly.
        def resolve(frame: Any) -> tuple[Any, None]:
            return resolve_for_operations(self._chip, [], frame=frame, solve_window=(0.0, 1.0)), None

        _, _, (result, _) = choose_default_frame(self._chip, resolve, None)
        return dict(result.resolved_frame.frequencies)

    def state(
        self,
        device_states: Mapping[str | BaseDevice, int] | str | None = None,
        /,
        **device_state_kwargs: int,
    ) -> State:
        """Dressed eigenstate for local-energy product-state labels.

        Validates the mapping (rejects ``bool``, non-int, and out-of-range
        indices) and returns the assigned dressed eigenvector. After
        :meth:`Chip.set_state_order`, a ``str`` shorthand (e.g. ``"eg1"``) is
        parsed via :func:`~quchip.chip.states.normalize_device_state_mapping`.
        Use :meth:`Chip.bare_state` for arbitrary kets.

        If the requested label's assignment overlap is low, the method warns
        and names :meth:`Chip.bare_state` as the product-state alternative.

        Safe in ``jax.jit``/``grad``/``vmap``. Under tracing, the method
        selects the eigenvector column through the array kernel, so a dressed
        initial state is differentiable end-to-end. The state's amplitude on
        its assigned product state is real and nonnegative
        (:func:`~quchip.engine.dressing.gauge_phases`).

        Parameters
        ----------
        device_states : mapping, str, or None, default=None
            Bare product-state label used for dressed assignment.
        **device_state_kwargs : int
            Per-device energy levels keyed by label.
        """
        resolved = normalize_device_state_mapping(self._chip, device_states, device_state_kwargs)
        self._label_from_resolved(resolved)
        return self._dressed_state(**resolved)
