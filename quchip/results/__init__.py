"""Backend-agnostic simulation output containers.

Whatever backend produces the solver output (QuTiP, dynamiqs/JAX, …), users see
only :class:`SimulationResult` and :class:`SimulationBatchResult`. Named
expectation-value traces use :class:`ObservableTrace`. External-plane amplitude,
quadrature, and photon flux use :class:`OutputFieldTrace`.
:func:`wrap_solver_result` wraps raw backend output into a
:class:`SimulationResult`. A partitioned solve (see
:mod:`quchip.dynamics.partitioned`) combines its per-component results into a
:class:`~quchip.results.partitioned.PartitionedSimulationResult`.
"""

from quchip.results.partitioned import PartitionedSimulationResult
from quchip.results.results import (
    ObservableTrace,
    OutputFieldTrace,
    SimulationBatchResult,
    SimulationResult,
    wrap_solver_result,
)
from quchip.results.channel import SubspaceChannel
from quchip.results.propagator import Propagator, SubspacePropagator
from quchip.results.trajectories import ClickRecords, MeasurementRecords, TrajectoryResult
from quchip.results.steady_state import SteadyStateBatchResult, SteadyStateResult
from quchip.results.input_output import (
    OutputCorrelationResult,
    OutputSpectrumResult,
    MeanFieldResponseResult,
    Resonance,
    ResonanceResult,
    SParameterResult,
)

from quchip.results.receiver import IQReceiver
from quchip.results.measurement import VNAMeasurement, VNAMeasurementSamples, VNAMeasurementStatistics

from quchip.results.terminal import IQReadout, StateMeasurement, StateSamples

__all__ = [
    "IQReadout",
    "StateMeasurement",
    "StateSamples",
    "IQReceiver",
    "VNAMeasurement",
    "VNAMeasurementSamples",
    "VNAMeasurementStatistics",
    "ObservableTrace",
    "OutputFieldTrace",
    "SimulationBatchResult",
    "SimulationResult",
    "TrajectoryResult",
    "MeasurementRecords",
    "ClickRecords",
    "SubspaceChannel",
    "Propagator",
    "SubspacePropagator",
    "SteadyStateResult",
    "SteadyStateBatchResult",
    "MeanFieldResponseResult",
    "SParameterResult",
    "ResonanceResult",
    "Resonance",
    "OutputSpectrumResult",
    "OutputCorrelationResult",
    "PartitionedSimulationResult",
    "wrap_solver_result",
]
