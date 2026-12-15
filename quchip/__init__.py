"""Public package surface for quchip.

``import quchip`` loads the core: the description of a chip, its resolution,
the statics, the reductions and the fits. The names of the extras, which are
the solves and their results, the pulse-level gate set, the plots and the
adapters, load on first use through the module-level :func:`__getattr__`. A
name whose library is missing raises ``ImportError`` with the install line.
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
import sys as _sys  # noqa: E402
from importlib import import_module  # noqa: E402
from importlib import metadata as _metadata  # noqa: E402
from importlib.util import find_spec as _find_spec  # noqa: E402
from typing import TYPE_CHECKING  # noqa: E402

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
from quchip.interop import EigenbasisDevice, ModelMapping
from quchip.inverse_design import FitADressResult, FitParameterReport, ObservableReport, fit_a_dress
from quchip.engine.dressing import DressedResult
from quchip.engine.states import CompactState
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
from quchip.utils.optional import import_optional as _import_optional
from quchip.utils.warning_categories import AccuracyWarning, AutoChoiceWarning, QuchipWarning


if TYPE_CHECKING:
    from quchip.backend import get_default_backend, set_default_backend
    from quchip.dynamics.monitoring import with_monitoring
    from quchip.dynamics.solve import (
        build_problem,
        build_steadystate_problem,
        simulate,
        solve_many,
        solve_problem,
        steadystate,
        steadystate_batch,
    )
    from quchip.dynamics.truncation import check_truncation, with_truncation
    from quchip.dynamics.vna import PortTone, VNA
    from quchip.gateset import GateCalibration, Knob, NativeGate, PulseGateSet, cross_resonance, drag_sx
    from quchip.results import (
        ClickRecords,
        MeanFieldResponseResult,
        MeasurementRecords,
        ObservableTrace,
        OutputCorrelationResult,
        OutputSpectrumResult,
        PartitionedSimulationResult,
        Propagator,
        Resonance,
        ResonanceResult,
        SParameterResult,
        SimulationBatchResult,
        SimulationResult,
        SteadyStateBatchResult,
        SteadyStateResult,
        SubspaceChannel,
        SubspacePropagator,
    )
    from quchip.results.measurement import VNAMeasurement, VNAMeasurementSamples, VNAMeasurementStatistics
    from quchip.results.receiver import IQReceiver
    from quchip.results.terminal import IQReadout, StateMeasurement, StateSamples
    from quchip.results.trajectories import TrajectoryResult
    from quchip.viz.chip import plot_energy_levels, plot_graph
    from quchip.viz.control import plot_sequence
    from quchip.viz.device import plot_wavefunction
    from quchip.viz.network import plot_port_network
    from quchip.viz.results import plot_expectation, plot_populations, plot_state, plot_wigner
    from quchip.interop.scqubits import from_scqubits, to_scqubits
    from quchip.interop.qutip_qip import from_qutip_qip, to_qutip_qip

# The names that load on first use: the module that defines them, and the extra that installs their library.
_FIRST_USE: dict[str, tuple[str, tuple[str, ...]]] = {
    "quchip.backend": ("dynamics", ("get_default_backend", "set_default_backend")),
    "quchip.dynamics.monitoring": ("dynamics", ("with_monitoring",)),
    "quchip.dynamics.solve": ("dynamics", (
        "build_problem",
        "build_steadystate_problem",
        "simulate",
        "solve_many",
        "solve_problem",
        "steadystate",
        "steadystate_batch",
    )),
    "quchip.dynamics.truncation": ("dynamics", ("check_truncation", "with_truncation")),
    "quchip.dynamics.vna": ("dynamics", ("PortTone", "VNA")),
    "quchip.gateset": ("dynamics", (
        "GateCalibration",
        "Knob",
        "NativeGate",
        "PulseGateSet",
        "cross_resonance",
        "drag_sx",
    )),
    "quchip.results": ("dynamics", (
        "ClickRecords",
        "MeanFieldResponseResult",
        "MeasurementRecords",
        "ObservableTrace",
        "OutputCorrelationResult",
        "OutputSpectrumResult",
        "PartitionedSimulationResult",
        "Propagator",
        "Resonance",
        "ResonanceResult",
        "SParameterResult",
        "SimulationBatchResult",
        "SimulationResult",
        "SteadyStateBatchResult",
        "SteadyStateResult",
        "SubspaceChannel",
        "SubspacePropagator",
    )),
    "quchip.results.measurement": ("dynamics", ("VNAMeasurement", "VNAMeasurementSamples", "VNAMeasurementStatistics")),
    "quchip.results.receiver": ("dynamics", ("IQReceiver",)),
    "quchip.results.terminal": ("dynamics", ("IQReadout", "StateMeasurement", "StateSamples")),
    "quchip.results.trajectories": ("dynamics", ("TrajectoryResult",)),
    "quchip.viz.chip": ("viz", ("plot_energy_levels", "plot_graph")),
    "quchip.viz.control": ("viz", ("plot_sequence",)),
    "quchip.viz.device": ("viz", ("plot_wavefunction",)),
    "quchip.viz.network": ("viz", ("plot_port_network",)),
    "quchip.viz.results": ("viz", ("plot_expectation", "plot_populations", "plot_state", "plot_wigner")),
    "quchip.interop.scqubits": ("scqubits", ("from_scqubits", "to_scqubits")),
    "quchip.interop.qutip_qip": ("qutip-qip", ("from_qutip_qip", "to_qutip_qip")),
}
_SOURCES = {name: (module, extra) for module, (extra, names) in _FIRST_USE.items() for name in names}
# The library whose absence makes each extra missing, with its name in the error message.
_EXTRA_LIBRARIES = {
    "dynamics": ("qutip", "QuTiP"),
    "viz": ("matplotlib", "Matplotlib"),
    "scqubits": ("scqubits", "scqubits"),
    "qutip-qip": ("qutip_qip", "qutip-qip"),
}


def _installed(extra: str) -> bool:
    """Return whether the library of an extra is installed, without importing it."""
    library = _EXTRA_LIBRARIES[extra][0]
    return _sys.modules.get(library) is not None or _find_spec(library) is not None


# The names of the core, then the names of each extra that is installed.
__all__ = [
    "CompactState",
    # Version
    "__version__",
    # Engine approximation strategies
    "Approximation",
    "Exact",
    "RWA",
    # Retained-space policies
    "ExcitationCutoff",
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
    # Sequence
    "QuantumSequence",
    # JAX compilation cache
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
    # Third-party interop
    "ModelMapping",
    "EigenbasisDevice",
]
if _installed("dynamics"):
    __all__ += [
        "build_problem",
        "build_steadystate_problem",
        "check_truncation",
        "ClickRecords",
        "cross_resonance",
        "drag_sx",
        "GateCalibration",
        "get_default_backend",
        "IQReadout",
        "IQReceiver",
        "Knob",
        "MeanFieldResponseResult",
        "MeasurementRecords",
        "NativeGate",
        "ObservableTrace",
        "OutputCorrelationResult",
        "OutputSpectrumResult",
        "PartitionedSimulationResult",
        "PortTone",
        "Propagator",
        "PulseGateSet",
        "Resonance",
        "ResonanceResult",
        "set_default_backend",
        "simulate",
        "SimulationBatchResult",
        "SimulationResult",
        "solve_many",
        "solve_problem",
        "SParameterResult",
        "StateMeasurement",
        "StateSamples",
        "steadystate",
        "steadystate_batch",
        "SteadyStateBatchResult",
        "SteadyStateResult",
        "SubspaceChannel",
        "SubspacePropagator",
        "TrajectoryResult",
        "VNA",
        "VNAMeasurement",
        "VNAMeasurementSamples",
        "VNAMeasurementStatistics",
        "with_monitoring",
        "with_truncation",
    ]
if _installed("viz"):
    __all__ += [
        "plot_energy_levels",
        "plot_expectation",
        "plot_graph",
        "plot_populations",
        "plot_port_network",
        "plot_sequence",
        "plot_state",
        "plot_wavefunction",
        "plot_wigner",
    ]
if _installed("scqubits"):
    __all__ += [
        "from_scqubits",
        "to_scqubits",
    ]
if _installed("qutip-qip"):
    __all__ += [
        "from_qutip_qip",
        "to_qutip_qip",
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


def __getattr__(name: str) -> object:
    """Import a name of an extra on first use, or raise ImportError with the install line without its library."""
    if name not in _SOURCES:
        raise AttributeError(f"module 'quchip' has no attribute {name!r}")
    module, extra = _SOURCES[name]
    library, shown = _EXTRA_LIBRARIES[extra]
    _import_optional(library, caller=f"quchip.{name}", extra=extra, library=shown)
    return getattr(import_module(module), name)


def __dir__() -> list[str]:
    """List the names of the module with every name of an extra, also one whose library is missing."""
    return sorted(set(globals()) | set(_SOURCES))
