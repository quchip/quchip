"""Public package surface for quchip.

The module-level :func:`__getattr__` loads the visualization helpers and the
optional third-party interop lazily, so ``import quchip`` stays fast and the
core install does not force an optional dependency.
"""

from __future__ import annotations

# ruff: noqa: E402

# JAX defaults to float32, which destroys precision for physics simulation.
# Enable x64 globally so envelope/Hamiltonian math, dressed-state analysis,
# and traced gradients all stay in double precision regardless of which
# backend the user picks. Must run before any quchip submodule import so
# JAX-derived dtypes are float64 from the start.
import jax as _jax

_jax.config.update("jax_enable_x64", True)
del _jax

import os  # noqa: E402
from importlib import import_module  # noqa: E402
from importlib import metadata as _metadata  # noqa: E402

# setuptools-scm derives the version from the git tag at install time.
try:
    __version__ = _metadata.version("quchip")
except _metadata.PackageNotFoundError:  # a source checkout that is not installed
    __version__ = "0+unknown"
del _metadata

# The chip, and with it the devices, loads before the engine, which reads the declarative signal programs.
import quchip.chip  # noqa: E402,F401
from quchip.analysis import (  # noqa: E402
    CRSusceptibilityResult,
    DispersiveReadoutResult,
    EffectiveHamiltonianResult,
    StaticZZResult,
    analyze_cr_susceptibility,
    analyze_dispersive_readout,
    analyze_static_zz,
    effective_hamiltonian,
)
from quchip.analysis.chip_analysis import KerrMatrix  # noqa: E402
from quchip.approximations import Approximation, Exact, RWA  # noqa: E402
from quchip.cutoff import ExcitationCutoff  # noqa: E402
from quchip.backend import get_default_backend, set_default_backend  # noqa: E402
from quchip.chip.effective import EffectiveTerms
from quchip.chip import (
    Port,
    PortNetwork,
    ComponentPort,
    NetworkPort,
    Capacitive,
    Chip,
    Coupling,
    CrossKerr,
    TunableCapacitive,
)
from quchip.control import (
    ChargeDrive,
    ControlEquipment,
    CosineEnvelope,
    CouplingDrive,
    Crosstalk,
    CrosstalkMatrix,
    Delay,
    DeviceDrive,
    Envelope,
    FluxDrive,
    Gain,
    Gaussian,
    GaussianDRAG,
    GaussianEdge,
    LinearRamp,
    ParametricDrive,
    PhaseDrive,
    Square,
    SquareWithGaussianEdges,
    TwoPhotonDrive,
)
from quchip.control.sequence import QuantumSequence
from quchip.gateset import GateCalibration, Knob, NativeGate, PulseGateSet, cross_resonance, drag_sx  # noqa: E402
from quchip.declarative import (
    CollapseChannel,
    CosineCoefficient,
    CouplingModel,
    DeviceModel,
    EndpointOps,
    LocalOps,
    TimeDependentTerm,
    Parameter,
    PhysicsExpr,
    Scalar,
    Setting,
    TimeCoefficient,
    as_operator_expr,
    as_scalar_expr,
    as_state_expr,
    parameter,
    setting,
    qnp,
)
from quchip.devices.fluxonium import Fluxonium
from quchip.devices.fock import FockDevice
from quchip.devices.kerr_cavity import KerrCavity
from quchip.devices.protocols import ChargeCoupled, FluxCoupled, PhaseCoupled
from quchip.devices.qubit import Qubit
from quchip.devices.resonator import Resonator
from quchip.devices.spaces import ChargeSpace, CustomSpace, FockSpace, LocalSpace, PhaseGridSpace, TruncationBoundary
from quchip.devices.transmon.charge_basis import ChargeBasisTransmon
from quchip.devices.transmon.duffing import DuffingTransmon
from quchip.devices.transmon.flux_tunable import FluxTunableTransmon
from quchip.dynamics.solve import (
    build_problem,
    build_steadystate_problem,
    simulate,
    solve_many,
    solve_problem,
    steadystate,
    steadystate_batch,
)
from quchip.dynamics.vna import PortTone, VNA
from quchip.interop import EigenbasisDevice, ModelMapping
from quchip.inverse_design import FitADressResult, FitParameterReport, ObservableReport, fit_a_dress
from quchip.engine.dressing import DressedResult
from quchip.engine.states import CompactState
from quchip.results import (
    ClickRecords,
    MeasurementRecords,
    ObservableTrace,
    PartitionedSimulationResult,
    SubspaceChannel,
    Propagator,
    SubspacePropagator,
    SimulationBatchResult,
    SimulationResult,
    SteadyStateBatchResult,
    SteadyStateResult,
    MeanFieldResponseResult,
    SParameterResult,
    ResonanceResult,
    Resonance,
    OutputCorrelationResult,
    OutputSpectrumResult,
)
from quchip.results.receiver import IQReceiver
from quchip.results.measurement import VNAMeasurement, VNAMeasurementStatistics, VNAMeasurementSamples
from quchip.sweep import SpectrumSweep, Sweep, ZippedSweep
from quchip.transformations import (
    ActivePatchResult,
    ChipTransform,
    EliminationError,
    EliminationResult,
    ReductionMap,
    SpectatorEliminationResult,
    active_patch,
    eliminate,
    eliminate_spectators,
)
from quchip.utils.constants import Phi_0, hbar, k_B
from quchip.utils.warning_categories import AccuracyWarning, AutoChoiceWarning, QuchipWarning

_LAZY_INTEROP_EXPORTS = {
    "from_scqubits": ("quchip.interop.scqubits", "from_scqubits"),
    "to_scqubits": ("quchip.interop.scqubits", "to_scqubits"),
    "from_qutip_qip": ("quchip.interop.qutip_qip", "from_qutip_qip"),
    "to_qutip_qip": ("quchip.interop.qutip_qip", "to_qutip_qip"),
}

_LAZY_VIZ_EXPORTS = {
    "plot_energy_levels": ("quchip.viz.chip", "plot_energy_levels"),
    "plot_expectation": ("quchip.viz.results", "plot_expectation"),
    "plot_graph": ("quchip.viz.chip", "plot_graph"),
    "plot_populations": ("quchip.viz.results", "plot_populations"),
    "plot_sequence": ("quchip.viz.control", "plot_sequence"),
    "plot_state": ("quchip.viz.results", "plot_state"),
    "plot_wavefunction": ("quchip.viz.device", "plot_wavefunction"),
    "plot_wigner": ("quchip.viz.results", "plot_wigner"),
}

from quchip.results.terminal import IQReadout, StateMeasurement, StateSamples

__all__ = [
    "CompactState",
    "check_truncation",
    "with_truncation",
    "with_monitoring",
    "TrajectoryResult",
    "MeasurementRecords",
    "ClickRecords",
    "SubspaceChannel",
    "Propagator",
    "SubspacePropagator",
    "IQReadout",
    "StateMeasurement",
    "StateSamples",
    # Version
    "__version__",
    # Engine approximation strategies
    "Approximation",
    "Exact",
    "RWA",
    # Retained-space policies
    "ExcitationCutoff",
    # Gate sets
    "GateCalibration",
    "Knob",
    "NativeGate",
    "PulseGateSet",
    "cross_resonance",
    "drag_sx",
    # Declarative extension API
    "CollapseChannel",
    "EffectiveTerms",
    "CouplingModel",
    "CosineCoefficient",
    "DeviceModel",
    "EndpointOps",
    "Envelope",
    "LocalOps",
    "TimeDependentTerm",
    "Parameter",
    "PhysicsExpr",
    "Scalar",
    "Setting",
    "TimeCoefficient",
    "as_operator_expr",
    "as_scalar_expr",
    "as_state_expr",
    "parameter",
    "setting",
    "qnp",
    # Devices
    "ChargeBasisTransmon",
    "ChargeSpace",
    "CustomSpace",
    "DuffingTransmon",
    "FockDevice",
    "FockSpace",
    "FluxTunableTransmon",
    "Fluxonium",
    "KerrCavity",
    "Qubit",
    "LocalSpace",
    "TruncationBoundary",
    "Resonator",
    # Coupling Protocols
    "ChargeCoupled",
    "PhaseCoupled",
    "PhaseGridSpace",
    "FluxCoupled",
    # Chip topology
    "Chip",
    "Capacitive",
    "Coupling",
    "CrossKerr",
    "TunableCapacitive",
    "DressedResult",
    "KerrMatrix",
    "Port",
    "PortNetwork",
    "ComponentPort",
    "NetworkPort",
    "ChipTransform",
    "EliminationError",
    "EliminationResult",
    "ReductionMap",
    "eliminate",
    "eliminate_spectators",
    "SpectatorEliminationResult",
    "ActivePatchResult",
    "active_patch",
    # Pulse envelopes
    "CosineEnvelope",
    "Gaussian",
    "GaussianDRAG",
    "LinearRamp",
    "GaussianEdge",
    "Square",
    "SquareWithGaussianEdges",
    # Simulation
    "simulate",
    "build_problem",
    "solve_problem",
    "solve_many",
    "steadystate",
    "steadystate_batch",
    "build_steadystate_problem",
    "ObservableTrace",
    "SimulationBatchResult",
    "SimulationResult",
    "SteadyStateResult",
    "SteadyStateBatchResult",
    "MeanFieldResponseResult",
    "IQReceiver",
    "VNAMeasurement",
    "VNAMeasurementStatistics",
    "VNAMeasurementSamples",
    "SParameterResult",
    "ResonanceResult",
    "Resonance",
    "OutputSpectrumResult",
    "OutputCorrelationResult",
    "PartitionedSimulationResult",
    # Sequence
    "QuantumSequence",
    # Backend management
    "get_default_backend",
    "set_default_backend",
    "enable_compilation_cache",
    # Warning categories
    "QuchipWarning",
    "AutoChoiceWarning",
    "AccuracyWarning",
    # Constants
    "k_B",
    "hbar",
    "Phi_0",
    # Control
    "CouplingDrive",
    "DeviceDrive",
    "Delay",
    "Gain",
    "ChargeDrive",
    "FluxDrive",
    "ParametricDrive",
    "PhaseDrive",
    "TwoPhotonDrive",
    "ControlEquipment",
    "Crosstalk",
    "CrosstalkMatrix",
    # Sweep
    "SpectrumSweep",
    "Sweep",
    "ZippedSweep",
    # Inverse design
    "fit_a_dress",
    "FitADressResult",
    "FitParameterReport",
    "ObservableReport",
    # Analysis
    "analyze_cr_susceptibility",
    "analyze_dispersive_readout",
    "analyze_static_zz",
    "effective_hamiltonian",
    "CRSusceptibilityResult",
    "DispersiveReadoutResult",
    "EffectiveHamiltonianResult",
    "StaticZZResult",
    "PortTone",
    "VNA",
    # Third-party interop
    "ModelMapping",
    "EigenbasisDevice",
    # Interop (lazy)
    "from_scqubits",
    "to_scqubits",
    "from_qutip_qip",
    "to_qutip_qip",
    # Visualization (lazy)
    "plot_energy_levels",
    "plot_expectation",
    "plot_graph",
    "plot_populations",
    "plot_sequence",
    "plot_state",
    "plot_wavefunction",
    "plot_wigner",
]


def enable_compilation_cache(path: str | None = None, *, min_compile_time_secs: float = 0.01) -> str:
    """Enable JAX's on-disk persistent compilation cache (opt-in).

    JAX compiles each traced kernel, such as the ``label_eigensystem`` scan,
    the ``eigh`` / ``diag`` / broadcast kernels and the dynamiqs solver steps,
    to XLA on its first call in a process. JAX memoizes these
    compilations in memory, but each *new* process compiles them again. This
    helper points JAX at a per-user on-disk cache, so a later process with a
    matching ``(shape, policy, jaxlib)`` fingerprint loads the compiled
    executable instead of recompiling.

    This helper is transparent to ``jit`` / ``grad`` / ``vmap``: it changes
    only where compiled artifacts live, never traced values or physics. The
    package never writes to the user's disk unless you call it explicitly. JAX
    keys cache entries on the ``jaxlib`` version, so a toolchain upgrade makes
    fresh entries instead of loading a stale executable.

    Parameters
    ----------
    path
        Cache directory. Defaults to ``$XDG_CACHE_HOME/quchip/jax`` (or
        ``~/.cache/quchip/jax``). This per-user path is never a shared or
        system path, so the cache stays in the user's trust boundary.
    min_compile_time_secs
        Do not cache kernels that compile faster than this time. The default
        ``0.01`` captures quchip's sub-second kernels, which the JAX default of
        ``~1s`` would never persist.

    Returns
    -------
    str
        The absolute cache directory now in use.
    """
    import jax

    if path is None:
        base = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
        path = os.path.join(base, "quchip", "jax")
    cache_dir = os.path.abspath(path)
    os.makedirs(cache_dir, exist_ok=True)

    jax.config.update("jax_compilation_cache_dir", cache_dir)
    jax.config.update("jax_persistent_cache_min_compile_time_secs", min_compile_time_secs)
    jax.config.update("jax_persistent_cache_min_entry_size_bytes", 0)
    return cache_dir


def __getattr__(name: str):
    """Resolve lazy exports on first access.

    The lookup order is optional third-party interop, then visualization
    helpers. An attribute that is not in either table raises the standard
    :class:`AttributeError`, so ``hasattr`` and ``dir`` behave correctly.
    """
    for lazy in (_LAZY_INTEROP_EXPORTS, _LAZY_VIZ_EXPORTS):
        if name in lazy:
            module_name, attr_name = lazy[name]
            return getattr(import_module(module_name), attr_name)
    raise AttributeError(f"module 'quchip' has no attribute {name!r}")


def __dir__() -> list[str]:
    """Include the lazy-export names with the eagerly bound module attributes.
    """
    # Without this function, `dir(quchip)` shows only the names already in
    # `globals()`. A lazy export resolves through `__getattr__`, so `hasattr`
    # and direct access work, but it does not appear in `dir()` or
    # tab-completion until first access.
    return sorted(set(globals()) | set(_LAZY_INTEROP_EXPORTS) | set(_LAZY_VIZ_EXPORTS))

from quchip.dynamics.truncation import check_truncation, with_truncation
from quchip.dynamics.monitoring import with_monitoring
from quchip.results.trajectories import TrajectoryResult
