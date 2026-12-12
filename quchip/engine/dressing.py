"""Assign dressed eigenvectors to bare product states, and build dressed results.

:func:`label_eigensystem` assigns each label of a :class:`BareProductReference`
a dressed eigenvector, and :func:`compute_overlaps` computes their overlaps.
The assignment kernel is inspired by SuperGrad's ``compute_energy_map``.
:class:`DressedResult` is the eager, label-keyed result of one dressed
eigensystem that ``Chip.dress()`` and ``EngineResult.dress()`` return.
"""

from __future__ import annotations

import itertools
import warnings
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Sequence

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from quchip.algebra import EigensystemData
from quchip.algebra.array import array_kernel
from quchip.engine.basis import apply_local_maps
from quchip.utils.jax_utils import concrete_array_module, contains_tracer, squared_magnitude
from quchip.utils.stack import user_stacklevel
from quchip.utils.warning_categories import AccuracyWarning

if TYPE_CHECKING:
    from quchip.engine.ir import EngineResult


@dataclass(frozen=True)
class Labeling:
    """A labeled assignment of dressed eigenstates to user-meaningful keys.

    The dataclass has only array fields and no embedded :class:`Reference`
    object, so it is a clean pytree under :func:`jax.jit`, :func:`jax.vmap`,
    and :func:`jax.grad`.

    ``indices`` is the integer assignment (non-differentiable, conceptually
    ``stop_gradient``'d). ``overlaps`` and ``margins`` are differentiable.
    Energies indexed *via* ``indices`` flow gradients through the gathered
    values, so ``eigvals[labeling.indices[k]]`` is differentiable with respect
    to parameters that affect ``eigvals``.
    """

    keys: tuple[Any, ...]
    indices: jnp.ndarray
    overlaps: jnp.ndarray
    margins: jnp.ndarray
    duplicates: jnp.ndarray


@dataclass(frozen=True)
class BareProductReference:
    """Bare product basis states in Kronecker order.

    Optional local vectors map each component's energy states into its solver
    basis, and None denotes an identity factor. The full product matrix is
    never built, and identity references reduce directly to ``|evecs|**2``.
    """

    dims: tuple[int, ...]
    local_vectors: tuple[Any | None, ...] = ()

    def __post_init__(self) -> None:
        if self.local_vectors and len(self.local_vectors) != len(self.dims):
            raise ValueError("Product references require one local factor per subsystem.")
        for dimension, vectors in zip(self.dims, self.local_vectors):
            if vectors is not None and vectors.shape != (dimension, dimension):
                raise ValueError("Local reference factors must match their subsystem dimensions.")

    @property
    def keys(self) -> tuple[tuple[int, ...], ...]:
        return tuple(itertools.product(*(range(d) for d in self.dims)))


def reference_amplitudes(reference: Any, evecs: jnp.ndarray) -> jnp.ndarray:
    """Express solver eigenvectors in the captured reference coordinates.

    Concrete inputs combine on the host, where they compile no device programs.
    """
    xp = concrete_array_module(evecs, reference.local_vectors)
    amplitudes = xp.asarray(evecs).reshape(*reference.dims, evecs.shape[-1])
    return apply_local_maps(xp, amplitudes, reference.local_vectors, adjoint=True).reshape(evecs.shape)


def label_weights(reference: Any, evecs: Any, row: int, columns: Sequence[int] | None = None) -> np.ndarray:
    """Return ``|<ref_row|psi_j>|**2`` of one bare product with the columns of concrete ``evecs``.

    ``row`` is the position of the bare product in ``reference.keys``, and
    ``columns`` selects columns, all by default. The values equal those of
    :func:`compute_overlaps`, without the full matrix.
    """
    levels = np.unravel_index(row, reference.dims)
    local = reference.local_vectors or (None,) * len(reference.dims)
    bare = np.ones(1, dtype=complex)
    for level, dimension, vectors in zip(levels, reference.dims, local):
        bare = np.kron(bare, np.eye(dimension)[level] if vectors is None else np.asarray(vectors)[:, level])
    matrix = np.asarray(evecs)
    return np.abs(bare.conj() @ (matrix if columns is None else matrix[:, list(columns)])) ** 2


def compute_overlaps(reference: Any, evecs: jnp.ndarray) -> jnp.ndarray:
    """``|<ref_k | psi_j>|**2`` matrix, shape ``(n_labels, n_dressed)``."""
    amplitudes = reference_amplitudes(reference, evecs)
    return squared_magnitude(amplitudes)


def _top2_margins(overlaps: jnp.ndarray) -> jnp.ndarray:
    """``top1 - top2`` overlap per row, the shared assignment-confidence margin.

    Extracts the two largest per-row overlaps via :func:`jax.lax.top_k` and
    returns their difference. The assignment reports this
    margin from the *unmasked* overlap matrix, so it is independent of the
    assignment order. For ``n_dressed == 1`` there is no runner-up, so the
    margin is the sole (max) overlap.
    """
    if overlaps.shape[1] > 1:
        top2 = lax.top_k(overlaps, 2)[0]  # (n_labels, 2), descending
        return top2[:, 0] - top2[:, 1]
    return overlaps[:, 0]


def assign_rowwise_greedy(
    overlaps: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Confidence-ordered row-greedy assignment, ``O(n_labels * n_dressed)``.

    The function visits labels (rows) in descending row-max-overlap order. Each
    label takes its highest-overlap *still-available* dressed index, and the
    function masks that column, so the result is a permutation. Each scan step is
    a single masked-row ``argmax`` over ``n_dressed`` columns, so the whole
    assignment is ``O(n_labels * n_dressed)``. For a square ``D = L**k`` overlap
    matrix, this is ``O(L**(2k))``. This is the SuperGrad / scqubits
    confidence-ordered greedy variant.

    A global greedy, which always commits the largest remaining entry, gives the
    same assignment in the near-permutation regime (dispersive or weak
    hybridization), where each bare label has a clearly dominant dressed
    eigenstate. The two can differ on strongly hybridized overlap matrices, where
    the assignment is ambiguous and ``Chip.dress`` already warns that bare labels
    are approximate. Row-max ties are broken by ascending index (``argsort``).

    Margins (``top1 - top2`` per label) come from the *unmasked* matrix via
    ``top_k``, so they do not depend on the order of assignment.
    Requires ``n_labels <= n_dressed``.
    """
    # Computing margins via top_k avoids a full per-row sort.
    n_labels, n_dressed = overlaps.shape
    if n_labels > n_dressed:
        raise ValueError(
            f"rowwise-greedy requires n_labels ({n_labels}) <= n_dressed ({n_dressed})"
        )

    margins = _top2_margins(overlaps)

    # Most-confident labels first. ``argsort`` is stable, so equal row maxima are
    # resolved by ascending label index.
    order = jnp.argsort(-jnp.max(overlaps, axis=1))

    neg_inf = jnp.asarray(-jnp.inf, dtype=overlaps.dtype)
    index_dtype = jnp.argmax(jnp.zeros((1,), dtype=overlaps.dtype)).dtype

    def step(carry, label_idx):
        col_avail, indices, chosens = carry
        row = jnp.where(col_avail, overlaps[label_idx], neg_inf)
        dressed_idx = jnp.argmax(row)
        indices = indices.at[label_idx].set(dressed_idx.astype(index_dtype))
        chosens = chosens.at[label_idx].set(overlaps[label_idx, dressed_idx])
        col_avail = col_avail.at[dressed_idx].set(False)
        return (col_avail, indices, chosens), None

    init = (
        jnp.ones((n_dressed,), dtype=bool),
        jnp.zeros((n_labels,), dtype=index_dtype),
        jnp.zeros((n_labels,), dtype=overlaps.dtype),
    )
    (_, indices, chosens), _ = lax.scan(step, init, xs=order)
    return indices, chosens, margins


@jax.jit
def _labeling_arrays(
    overlaps: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """JIT-compiled numeric core: ``overlaps -> (indices, chosen, margins, duplicates)``.

    The assignment runs a ``lax.scan``. Without JIT, every primitive
    of that scan dispatches separately
    through JAX, costing ~30 ms for a modest Hilbert space. Wrapping the core
    in :func:`jax.jit` fuses the whole scan into a single compiled XLA call
    (compiled once per shape and cached for the session),
    which is the dominant cost of the eager dressing path
    (``Chip.state``/``Chip.freq``/``Chip.dress``).

    ``jax.jit`` is transparent to ``grad``/``vmap``: under an outer trace
    this inlines, so differentiability and batching are unchanged.
    """
    indices, chosen_overlaps, margins = assign_rowwise_greedy(overlaps)
    n_dressed = overlaps.shape[1]
    counts = jnp.bincount(indices, length=n_dressed)
    duplicates = counts[indices] > 1
    return indices, chosen_overlaps, margins, duplicates


# One rule for the quality of a dressed label assignment, from the squared overlap of the label's bare
# product with its assigned dressed state and the margin to the runner-up. An overlap above one half makes the
# assignment unique; below it, or at a vanishing margin, frequencies and frame references raise. Below
# WEAK_OVERLAP, state queries warn once per chip analysis.
WEAK_OVERLAP = 0.9
AMBIGUOUS_OVERLAP = 0.5
AMBIGUOUS_MARGIN = 1e-8
# A value that adds labelled energies with coefficients warns when a label it reads keeps more than this bare
# weight in dressed states whose labels enter with another coefficient, since the value can then depend on
# which of those states carries the label.
LABEL_WEIGHT_LIMIT = 0.1


def ambiguous_assignment(overlap: Any, margin: Any) -> str | None:
    """Return ``overlap=..., margin=...`` when a dressed label assignment is ambiguous, else ``None``.

    A traced overlap or margin is not checked.
    """
    from quchip.utils.jax_utils import maybe_concrete_scalar

    overlap = maybe_concrete_scalar(overlap)
    margin = maybe_concrete_scalar(margin)
    if overlap is None or margin is None or (overlap >= AMBIGUOUS_OVERLAP and margin > AMBIGUOUS_MARGIN):
        return None
    return f"overlap={overlap:.6g}, margin={margin:.6g}"


def warn_weak_assignment(analysis: Any, label: tuple[int, ...], overlap: Any) -> None:
    """Warn, once per chip analysis, when a requested label keeps less than :data:`WEAK_OVERLAP` of its bare product.

    Every calculation that selects the dressed state of a label calls this. A traced
    overlap does not warn. The warning names the first caller outside quchip.
    ``label`` is the product label of local energy levels, and ``overlap`` the
    squared overlap of the assigned dressed state with the bare product.
    """
    from quchip.utils.jax_utils import maybe_concrete_scalar

    value = maybe_concrete_scalar(overlap)
    if value is None or value >= WEAK_OVERLAP or analysis._weak_label_warned:
        return
    analysis._weak_label_warned = True
    warnings.warn(
        f"Dressed label {tuple(int(level) for level in label)} keeps less than 90% of its bare product state, so it "
        "names a hybridized eigenstate. chip.dress().assignment_overlaps lists every label; chip.bare_state() "
        "gives the product.",
        AccuracyWarning,
        stacklevel=user_stacklevel(),
    )


def gauge_phases(amplitudes: Any, indices: Any) -> Any:
    """Return the phase factor that makes each column's assigned reference amplitude real and nonnegative.

    ``amplitudes`` holds ``<ref_k|psi_j>`` of the dressed columns, with shape
    ``(n_labels, n_dressed)``, and ``indices`` the column assigned to each
    reference label.

    Notes
    -----
    The anchor of a column is its amplitude on the label assigned to it. A
    one-to-one assignment can give a column whose assigned amplitude is zero.
    When that amplitude is not above a floor, the square root of the
    floating-point epsilon, and for an unassigned column, the anchor is the
    first amplitude within a relative
    ``1e-6`` of the column's largest magnitude. The factor of a column is
    ``conj(anchor) / |anchor|``. The rule is piecewise: the phase can jump
    where the assigned amplitude crosses the floor or where the fallback
    selects another amplitude. A phase cannot fix a rotation, so an exactly
    degenerate eigenspace keeps the basis of the eigensolver.
    """
    xp = concrete_array_module(amplitudes, indices)
    amplitudes = xp.asarray(amplitudes)
    columns = amplitudes.shape[-1]
    span = xp.arange(columns)
    magnitudes = xp.abs(amplitudes)
    peak = xp.max(magnitudes, axis=0)
    fallback = amplitudes[xp.argmax(magnitudes >= (1.0 - 1e-6) * peak, axis=0), span]
    labels = xp.arange(len(indices))
    rows: Any
    assigned: Any
    if xp is np:
        rows, assigned = np.zeros(columns, dtype=int), np.zeros(columns, dtype=bool)
        rows[np.asarray(indices)] = labels
        assigned[np.asarray(indices)] = True
    else:
        rows = jnp.zeros(columns, dtype=int).at[indices].set(labels)
        assigned = jnp.zeros(columns, dtype=bool).at[indices].set(True)
    own = amplitudes[rows, span]
    floor = float(np.sqrt(np.finfo(magnitudes.dtype).eps))
    anchor = xp.where(assigned & (xp.abs(own) > floor), own, fallback)
    return xp.conj(anchor) / xp.abs(anchor)


def label_eigensystem(evecs: jnp.ndarray, reference: Any) -> Labeling:
    """Pure-JAX labeling kernel.

    ``evecs`` holds the eigenvectors as columns, with shape ``(dim, n_dressed)``,
    and ``reference`` is the :class:`BareProductReference` that defines what label
    keys mean. The assignment is :func:`assign_rowwise_greedy`. The caller gets
    energies as ``evals[labeling.indices[k]]``.
    """
    overlaps = compute_overlaps(reference, evecs)
    arrays = _labeling_arrays(overlaps)
    if not contains_tracer(arrays):
        # Host copies of a concrete labeling: looking labels up compiles nothing.
        arrays = tuple(np.asarray(array) for array in arrays)
    indices, chosen_overlaps, margins, duplicates = arrays
    return Labeling(
        keys=tuple(reference.keys),
        indices=indices,
        overlaps=chosen_overlaps,
        margins=margins,
        duplicates=duplicates,
    )


DRESS_TRACING_ERROR = (
    "Dressing returns a concrete dict-keyed DressedResult and is not "
    "traceable under jax.jit/grad/vmap. Use Chip.energy(), Chip.freq(), "
    "Chip.dispersive_shift(), or Chip.state() inside transforms — they "
    "route through the array-only kernel in quchip.engine.dressing and stay "
    "differentiable."
)


@dataclass
class DressedResult:
    """Store a frozen snapshot of a dressed-state diagonalization.

    Attributes
    ----------
    eigenvalues : array-like
        Sorted dressed eigenvalues in GHz.
    eigenstates : array-like
        Kernel kets in the same order as ``eigenvalues``, with
        the phases of ``eigenvector_matrix``. They are built lazily on
        first access from the underlying
        :class:`~quchip.algebra.containers.EigensystemData`. The dressing and
        sweep hot path never touches them, so the kernel builds per-column
        kets only on request.
    state_map : dict[tuple[int, ...], int]
        Map from each bare product-basis label (one int per device) to the
        dressed eigenstate index with the largest overlap.
    dressed_eigenvalues : dict[tuple[int, ...], Any]
        Dressed eigenvalue for each assigned bare label, the direct lookup path
        for :meth:`Chip.energy`.
    assignment_overlaps : dict[tuple[int, ...], float]
        ``|⟨bare|dressed⟩|²`` of each assignment. Values below
        ``overlap_threshold`` flag hybridization.
    hybridized_labels : tuple[tuple[int, ...], ...]
        Bare labels whose assignment quality is below ``overlap_threshold``. A
        non-empty tuple triggers a user warning at dress time.
    bare_labels : tuple[tuple[int, ...], ...]
        Labels of the product energy levels exposed by the chip's resolved
        local dimensions, in chip order.
    bare_labels_by_dressed_index : dict[int, tuple[int, ...]]
        Inverse of :attr:`state_map`: dressed index → assigned bare label.
    eigenvector_matrix : array-like or None
        Dressed eigenvectors as columns, in the resolved solver basis, used by
        :meth:`ChipAnalysis.operator_in_dressed_basis` and
        :meth:`ChipAnalysis.state_components`. Each column has a real,
        nonnegative amplitude on its assigned bare state
        (:func:`~quchip.engine.dressing.gauge_phases`).
    overlap_threshold : float
        Minimum overlap for a confident assignment.
    labeling : str
        Algorithm id (currently only ``"DE"``). It resolves to the confidence-ordered
        row-greedy overlap-matching policy run by :meth:`ChipAnalysis.dress`
        (:func:`~quchip.engine.dressing.assign_rowwise_greedy`).
    """

    eigenvalues: Any
    state_map: dict[tuple[int, ...], int]
    dressed_eigenvalues: dict[tuple[int, ...], Any]
    assignment_overlaps: dict[tuple[int, ...], float]
    hybridized_labels: tuple[tuple[int, ...], ...]
    bare_labels: tuple[tuple[int, ...], ...]
    bare_labels_by_dressed_index: dict[int, tuple[int, ...]]
    eigenvector_matrix: Any = None
    overlap_threshold: float = 0.5
    labeling: str = "DE"
    _eigensystem: EigensystemData | None = None

    @property
    def eigenstates(self) -> Any:
        """Kernel eigenstate kets, built on first use."""
        assert self._eigensystem is not None, "DressedResult holds its eigensystem"
        return self._eigensystem.eigenstates

    def _leading_eigenstates(self, count: int) -> list[Any]:
        """Return the kets of the first ``count`` dressed states, and build no other ket."""
        assert self._eigensystem is not None, "DressedResult holds its eigensystem"
        return self._eigensystem.leading_eigenstates(count)

    def __getstate__(self) -> dict[str, Any]:
        """Return the values without the built kets, which the loaded result builds on first use."""
        state = self.__dict__.copy()
        if self._eigensystem is not None:
            state["_eigensystem"] = replace(self._eigensystem, _states_cache=None)
        return state


def materialize_dressed_result(
    eigenvalues: Any,
    eigenvector_matrix: Any,
    eigensystem: EigensystemData,
    kernel_labeling: Labeling,
    *,
    overlap_threshold: float,
    labeling: str,
) -> DressedResult:
    """Build the eager label-keyed result shared by chip and resolved dressing."""
    if contains_tracer((kernel_labeling.indices, kernel_labeling.overlaps)):
        raise RuntimeError(DRESS_TRACING_ERROR)

    bare_labels = kernel_labeling.keys
    indices_np = np.asarray(kernel_labeling.indices)
    overlaps_np = np.asarray(kernel_labeling.overlaps)
    state_map: dict[tuple[int, ...], int] = {}
    bare_labels_by_dressed_index: dict[int, tuple[int, ...]] = {}
    assignment_overlaps: dict[tuple[int, ...], float] = {}
    dressed_eigenvalues: dict[tuple[int, ...], Any] = {}
    for k, bare_label in enumerate(bare_labels):
        index = int(indices_np[k])
        state_map[bare_label] = index
        bare_labels_by_dressed_index[index] = bare_label
        assignment_overlaps[bare_label] = float(overlaps_np[k])
        dressed_eigenvalues[bare_label] = eigenvalues[index]

    hybridized_labels = tuple(
        bare_label
        for bare_label in bare_labels
        if assignment_overlaps[bare_label] < overlap_threshold
    )
    if hybridized_labels:
        # Fixed text, so the default warning filter shows it once per call
        # site instead of once per sweep point.
        warnings.warn(
            "Some dressed labels keep less than overlap_threshold of their bare product state; "
            "DressedResult.hybridized_labels lists them.",
            AccuracyWarning,
            stacklevel=user_stacklevel(),
        )

    return DressedResult(
        eigenvalues=eigenvalues,
        state_map=state_map,
        dressed_eigenvalues=dressed_eigenvalues,
        assignment_overlaps=assignment_overlaps,
        hybridized_labels=hybridized_labels,
        bare_labels=bare_labels,
        bare_labels_by_dressed_index=bare_labels_by_dressed_index,
        eigenvector_matrix=eigenvector_matrix,
        overlap_threshold=float(overlap_threshold),
        labeling=labeling,
        _eigensystem=eigensystem,
    )


def dress_engine_result(
    result: "EngineResult",
    *,
    at_time: Any | None = None,
    overlap_threshold: float = 0.5,
    labeling: str = "DE",
) -> DressedResult:
    """Compute the instantaneous dressed eigensystem of an engine snapshot."""
    if labeling != "DE":
        raise ValueError(f"Unsupported labeling {labeling!r}. Only 'DE' is implemented.")
    reference = result._dressing_reference
    if reference is None:
        raise RuntimeError(
            "EngineResult has no resolved dressing context; obtain it from Chip.resolve() "
            "or a built solve problem."
        )
    if result.dynamic_terms and at_time is None:
        raise ValueError(
            "A dynamic EngineResult requires dress(at_time=...); this is an "
            "instantaneous eigensystem, not a Floquet analysis."
        )
    _require_eigensystem_memory(result.dims)
    hamiltonian = result.hamiltonian().matrix(t=at_time, backend=array_kernel())
    if contains_tracer((hamiltonian, reference.local_vectors)):
        raise RuntimeError(DRESS_TRACING_ERROR)
    eigenvalues, eigenvector_matrix, kernel_labeling = _labeled_kernel_eigensystem(
        hamiltonian, result.dims, reference)
    eigensystem = eigensystem_with_kets(eigenvalues, eigenvector_matrix, result.dims)
    if result.excitation_space is not None:
        kernel_labeling = replace(kernel_labeling, keys=tuple(map(tuple, result.excitation_space.levels.tolist())))
    return materialize_dressed_result(
        eigensystem.eigenvalues,
        eigensystem.eigenvector_matrix,
        eigensystem,
        kernel_labeling,
        overlap_threshold=float(overlap_threshold),
        labeling=labeling,
    )


def _labeled_kernel_eigensystem(matrix: Any, dims: Sequence[int], reference: Any) -> tuple[Any, Any, Labeling]:
    """Diagonalize a Hermitian matrix on the array kernel, label it and fix the phases.

    Numbers go through ``scipy.linalg.eigh`` and traced values through
    ``jax.numpy.linalg.eigh``. Each eigenvector then has a real, nonnegative
    amplitude on its assigned bare state (:func:`gauge_phases`). A phase
    cannot fix a rotation, so an exactly degenerate eigenspace keeps the basis
    of the eigensolver.
    """
    kernel = array_kernel()
    dims = list(dims)
    eigensystem = kernel.eigensystem_data(kernel.from_array(matrix, dims=[dims, dims]))
    raw = eigensystem.eigenvector_matrix
    labeling = label_eigensystem(raw, reference)
    phases = gauge_phases(reference_amplitudes(reference, raw), labeling.indices)
    xp = concrete_array_module(raw, phases)
    return eigensystem.eigenvalues, xp.asarray(raw) * phases, labeling


@dataclass(frozen=True, eq=False)
class _ColumnKets:
    """Build kets on demand from the saved eigenvector matrix and tensor dimensions."""

    eigenvector_matrix: Any
    dims: list[list[int]]

    def __call__(self, count: int | None = None) -> list[Any]:
        algebra = array_kernel()
        return [algebra.from_array(self.eigenvector_matrix[:, index:index + 1], dims=self.dims)
                for index in range(self.eigenvector_matrix.shape[1] if count is None else count)]


def eigensystem_with_kets(eigenvalues: Any, eigenvector_matrix: Any, dims: Sequence[int]) -> EigensystemData:
    """Return a kernel eigensystem that builds kets on first use, one per column."""
    build_states = _ColumnKets(eigenvector_matrix, [list(dims), [1] * len(dims)])
    return EigensystemData(eigenvalues=eigenvalues, eigenvector_matrix=eigenvector_matrix,
                           _states_builder=build_states, _leading_states_builder=build_states)


def _require_eigensystem_memory(dims: Sequence[int]) -> None:
    """Raise :class:`MemoryError` before a full static eigensystem that cannot fit."""
    from quchip.utils.memory import eigensystem_bytes, require_memory

    dimension = int(np.prod(dims))
    require_memory(eigensystem_bytes(dimension), task=f"Full static eigensystem (dimension {dimension})",
                   remedy="Use a model that conserves N and calculate by label, or reduce the model.")


def labeled_eigensystem(engine_result: "EngineResult") -> tuple[Any, Any, Labeling]:
    """Diagonalize a static analysis result on the array kernel and assign its bare product labels.

    Returns ``(eigenvalues, eigenvector_matrix, labeling)`` as numbers, and
    traced Hamiltonians stay traced. Each eigenvector follows the phase
    convention of :func:`~quchip.engine.dressing.gauge_phases`. ``engine_result``
    is the static lab-frame model of a chip.
    """
    from quchip.engine.assembly import analysis_matrix_ghz

    reference = engine_result._dressing_reference
    assert reference is not None, "a resolved analysis captures its dressing reference"
    _require_eigensystem_memory(engine_result.dims)
    return _labeled_kernel_eigensystem(analysis_matrix_ghz(engine_result), engine_result.dims, reference)
