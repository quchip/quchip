"""Time-correlated drift of device and control parameters.

A drift process gives a random offset that evolves in lab time between
calibration steps. Lab time is in seconds here, because drift acts over
minutes and hours. Each process advances with its exact transition law, so a
step of any length samples the same statistics as many short steps.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

__all__ = ["Drift", "DriftProcess", "OrnsteinUhlenbeck", "PinkNoise", "RandomTelegraph"]


class DriftProcess:
    """Base class of stationary drift processes.

    A process holds no state. :meth:`initial` draws a state array from the
    stationary distribution, :meth:`advance` moves it forward by a time step,
    and :meth:`value` reads the offsets. The arrays hold one independent copy
    of the process per entry of ``shape``.
    """

    def initial(self, rng: np.random.Generator, shape: tuple[int, ...]) -> np.ndarray:
        """Draw a state from the stationary distribution.

        Parameters
        ----------
        rng : numpy.random.Generator
            Random generator.
        shape : tuple of int
            Number of independent copies of the process.
        """
        raise NotImplementedError

    def advance(self, state: np.ndarray, dt: float, rng: np.random.Generator) -> np.ndarray:
        """Return the state after ``dt`` seconds of lab time.

        Parameters
        ----------
        state : numpy.ndarray
            State from :meth:`initial` or an earlier :meth:`advance`.
        dt : float
            Nonnegative time step in s.
        rng : numpy.random.Generator
            Random generator.
        """
        raise NotImplementedError

    def value(self, state: np.ndarray) -> np.ndarray:
        """Return the offsets of a state.

        Parameters
        ----------
        state : numpy.ndarray
            State from :meth:`initial` or :meth:`advance`.
        """
        return np.asarray(state, dtype=float)

    @property
    def std(self) -> float:
        """Stationary standard deviation of the offset."""
        raise NotImplementedError


def _check_step(dt: float) -> float:
    dt = float(dt)
    if not math.isfinite(dt) or dt < 0:
        raise ValueError(f"The drift time step must be finite and nonnegative, got {dt!r} s.")
    return dt


@dataclass(frozen=True)
class OrnsteinUhlenbeck(DriftProcess):
    """Gaussian offset that relaxes toward zero with one correlation time.

    The offset ``x`` obeys ``dx = -x dt / tau + sigma sqrt(2 / tau) dW``. Its
    stationary distribution is normal with standard deviation ``sigma``, and
    its autocorrelation is ``sigma**2 exp(-|t| / tau)``.

    Parameters
    ----------
    sigma : float
        Stationary standard deviation, in the unit of the drifting parameter.
    correlation_time : float
        Correlation time ``tau`` in s.

    Notes
    -----
    A step of length ``dt`` uses the exact transition
    ``x -> x exp(-dt/tau) + sigma sqrt(1 - exp(-2 dt/tau)) xi`` with standard
    normal ``xi`` (Gillespie, Phys. Rev. E 54, 2084 (1996)).
    """

    sigma: float
    correlation_time: float

    def __post_init__(self) -> None:
        if not math.isfinite(self.sigma) or self.sigma < 0:
            raise ValueError("sigma must be finite and nonnegative.")
        if not math.isfinite(self.correlation_time) or self.correlation_time <= 0:
            raise ValueError("correlation_time must be positive (s).")

    def initial(self, rng: np.random.Generator, shape: tuple[int, ...]) -> np.ndarray:
        """Draw stationary offsets.

        Parameters
        ----------
        rng : numpy.random.Generator
            Random generator.
        shape : tuple of int
            Number of independent copies.
        """
        return self.sigma * rng.standard_normal(shape)

    def advance(self, state: np.ndarray, dt: float, rng: np.random.Generator) -> np.ndarray:
        """Return the offsets after ``dt`` seconds.

        Parameters
        ----------
        state : numpy.ndarray
            Current offsets.
        dt : float
            Nonnegative time step in s.
        rng : numpy.random.Generator
            Random generator.
        """
        decay = math.exp(-_check_step(dt) / self.correlation_time)
        noise = self.sigma * math.sqrt(max(0.0, 1.0 - decay * decay))
        return decay * np.asarray(state, dtype=float) + noise * rng.standard_normal(np.shape(state))

    @property
    def std(self) -> float:
        """Stationary standard deviation of the offset."""
        return float(self.sigma)


@dataclass(frozen=True)
class RandomTelegraph(DriftProcess):
    """Offset that jumps between two values at random times.

    The process models a two-level fluctuator, such as a two-level system
    (TLS) that shifts a qubit frequency or lowers its T1 while it is in one
    state. It jumps from ``values[0]`` to ``values[1]`` at rate ``rates[0]``
    and back at rate ``rates[1]``.

    Parameters
    ----------
    values : tuple of float, default (-1.0, 1.0)
        The two offsets, in the unit of the drifting parameter.
    rates : tuple of float, default (1.0, 1.0)
        Switching rates in 1/s, from the first value to the second and back.

    Notes
    -----
    With total rate ``k = rates[0] + rates[1]``, a step of length ``dt`` ends
    in the second value with probability
    ``p1 + (s - p1) exp(-k dt)``, where ``s`` is 1 in the second value and 0
    in the first, and ``p1 = rates[0] / k`` is the stationary occupation of the
    second value. The autocorrelation decays as ``exp(-k |t|)``.
    """

    values: tuple[float, float] = (-1.0, 1.0)
    rates: tuple[float, float] = (1.0, 1.0)

    def __post_init__(self) -> None:
        values = tuple(float(value) for value in self.values)
        rates = tuple(float(rate) for rate in self.rates)
        if len(values) != 2 or len(rates) != 2:
            raise ValueError("A telegraph process needs two values and two rates.")
        if not all(math.isfinite(value) for value in values):
            raise ValueError("Telegraph values must be finite.")
        if not all(math.isfinite(rate) and rate > 0 for rate in rates):
            raise ValueError("Telegraph rates must be positive (1/s).")
        object.__setattr__(self, "values", values)
        object.__setattr__(self, "rates", rates)

    @property
    def occupation(self) -> float:
        """Stationary probability of the second value."""
        return self.rates[0] / (self.rates[0] + self.rates[1])

    def initial(self, rng: np.random.Generator, shape: tuple[int, ...]) -> np.ndarray:
        """Draw stationary states, 0 for the first value and 1 for the second.

        Parameters
        ----------
        rng : numpy.random.Generator
            Random generator.
        shape : tuple of int
            Number of independent copies.
        """
        return (rng.random(shape) < self.occupation).astype(float)

    def advance(self, state: np.ndarray, dt: float, rng: np.random.Generator) -> np.ndarray:
        """Return the states after ``dt`` seconds.

        Parameters
        ----------
        state : numpy.ndarray
            Current states, 0 or 1.
        dt : float
            Nonnegative time step in s.
        rng : numpy.random.Generator
            Random generator.
        """
        relax = math.exp(-_check_step(dt) * (self.rates[0] + self.rates[1]))
        state = np.asarray(state, dtype=float)
        second = self.occupation + (state - self.occupation) * relax
        return (rng.random(state.shape) < second).astype(float)

    def value(self, state: np.ndarray) -> np.ndarray:
        """Return the offsets of the states.

        Parameters
        ----------
        state : numpy.ndarray
            States, 0 or 1.
        """
        state = np.asarray(state, dtype=float)
        return self.values[0] + (self.values[1] - self.values[0]) * state

    @property
    def std(self) -> float:
        """Stationary standard deviation of the offset."""
        p = self.occupation
        return abs(self.values[1] - self.values[0]) * math.sqrt(p * (1.0 - p))


@dataclass(frozen=True)
class PinkNoise(DriftProcess):
    """Gaussian offset with a 1/f power spectrum between two corner frequencies.

    The offset is a sum of independent Ornstein-Uhlenbeck processes whose
    correlation times are spaced evenly in logarithm between
    ``1 / (2 pi f_max)`` and ``1 / (2 pi f_min)``, with equal variances. Their
    Lorentzian spectra add to a spectrum close to ``1/f`` between the corners,
    flat below ``f_min`` and ``1/f**2`` above ``f_max``.

    Parameters
    ----------
    sigma : float
        Stationary standard deviation of the sum, in the unit of the drifting
        parameter.
    f_min, f_max : float
        Corner frequencies in Hz, with ``0 < f_min < f_max``.
    components : int or None, default=None
        Number of Ornstein-Uhlenbeck terms. ``None`` uses one per factor of
        ten in frequency, plus one, so the spectrum ripples by less than
        about 1 dB.

    Notes
    -----
    This is the usual superposition of Lorentzian fluctuators for flux and
    charge 1/f noise (Dutta and Horn, Rev. Mod. Phys. 53, 497 (1981)).
    """

    sigma: float
    f_min: float
    f_max: float
    components: int | None = None
    _taus: tuple[float, ...] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not math.isfinite(self.sigma) or self.sigma < 0:
            raise ValueError("sigma must be finite and nonnegative.")
        if not (0 < self.f_min < self.f_max) or not math.isfinite(self.f_max):
            raise ValueError("PinkNoise needs 0 < f_min < f_max (Hz).")
        count = self.components
        if count is None:
            count = int(math.ceil(math.log10(self.f_max / self.f_min))) + 1
        if isinstance(count, bool) or int(count) != count or count < 1:
            raise ValueError("components must be a positive integer or None.")
        count = int(count)
        object.__setattr__(self, "components", count)
        frequencies = np.geomspace(self.f_min, self.f_max, count)
        object.__setattr__(self, "_taus", tuple(float(1.0 / (2 * math.pi * f)) for f in frequencies))

    @property
    def correlation_times(self) -> tuple[float, ...]:
        """Correlation times of the Ornstein-Uhlenbeck terms, in s."""
        return self._taus

    def _parts(self) -> list[OrnsteinUhlenbeck]:
        part_sigma = self.sigma / math.sqrt(len(self._taus))
        return [OrnsteinUhlenbeck(part_sigma, tau) for tau in self._taus]

    def initial(self, rng: np.random.Generator, shape: tuple[int, ...]) -> np.ndarray:
        """Draw stationary states, with the terms on the last axis.

        Parameters
        ----------
        rng : numpy.random.Generator
            Random generator.
        shape : tuple of int
            Number of independent copies.
        """
        return np.stack([part.initial(rng, shape) for part in self._parts()], axis=-1)

    def advance(self, state: np.ndarray, dt: float, rng: np.random.Generator) -> np.ndarray:
        """Return the states after ``dt`` seconds.

        Parameters
        ----------
        state : numpy.ndarray
            Current states, with the terms on the last axis.
        dt : float
            Nonnegative time step in s.
        rng : numpy.random.Generator
            Random generator.
        """
        state = np.asarray(state, dtype=float)
        return np.stack(
            [part.advance(state[..., index], dt, rng) for index, part in enumerate(self._parts())], axis=-1
        )

    def value(self, state: np.ndarray) -> np.ndarray:
        """Return the summed offsets.

        Parameters
        ----------
        state : numpy.ndarray
            States, with the terms on the last axis.
        """
        return np.sum(np.asarray(state, dtype=float), axis=-1)

    @property
    def std(self) -> float:
        """Stationary standard deviation of the offset."""
        return float(self.sigma)


def _as_processes(value: Any, name: str) -> tuple[DriftProcess, ...]:
    if value is None:
        return ()
    items = value if isinstance(value, (tuple, list)) else (value,)
    for item in items:
        if not isinstance(item, DriftProcess):
            raise TypeError(f"Drift {name} must be a DriftProcess or a sequence of them, got {type(item).__name__}.")
    return tuple(items)


@dataclass(frozen=True)
class Drift:
    """Drift of qubit frequencies, drive amplitudes and relaxation times.

    Each field takes a process or a sequence of processes whose offsets add.
    Every qubit or line gets independent copies of each process, except
    ``common_amplitude``, which is shared by all lines.

    Parameters
    ----------
    frequency : DriftProcess or sequence or None, default=None
        Additive offset of each qubit's frequency parameter, in GHz.
    amplitude : DriftProcess or sequence or None, default=None
        Relative offset of each drive line's gain: the line delivers
        ``(1 + x)`` times its programmed signal.
    common_amplitude : DriftProcess or sequence or None, default=None
        Relative gain offset shared by every line, for example from the
        temperature of the control electronics.
    t1 : DriftProcess or sequence or None, default=None
        Relative offset of each qubit's T1: ``T1 (1 + x)``, kept at or above
        5 % of the nominal value. The pure-dephasing time stays fixed, so T2
        follows T1.

    Notes
    -----
    Typical magnitudes from measurements on transmon processors: qubit
    frequencies wander by 1-20 kHz with 1/f and telegraph character (Burnett
    et al., npj Quantum Inf. 5, 54 (2019)); drive amplitudes drift by 0.5-6 %
    over hours with the electronics temperature; T1 fluctuates by 20-50 % with
    switching times of minutes to hours (Klimov et al., Phys. Rev. Lett. 121,
    090502 (2018)).
    """

    frequency: Any = None
    amplitude: Any = None
    common_amplitude: Any = None
    t1: Any = None

    def __post_init__(self) -> None:
        for name in ("frequency", "amplitude", "common_amplitude", "t1"):
            object.__setattr__(self, name, _as_processes(getattr(self, name), name))

    @property
    def active(self) -> bool:
        """Whether any field has a process."""
        return bool(self.frequency or self.amplitude or self.common_amplitude or self.t1)

    def initial(self, rng: np.random.Generator, qubits: int, lines: int) -> dict[str, list[np.ndarray]]:
        """Draw stationary states of every process.

        Parameters
        ----------
        rng : numpy.random.Generator
            Random generator.
        qubits : int
            Number of drifting qubits.
        lines : int
            Number of drifting drive lines.
        """
        shapes = {"frequency": (qubits,), "amplitude": (lines,), "common_amplitude": (1,), "t1": (qubits,)}
        return {name: [process.initial(rng, shape) for process in getattr(self, name)]
                for name, shape in shapes.items()}

    def advance(self, state: dict[str, list[np.ndarray]], dt: float,
                rng: np.random.Generator) -> dict[str, list[np.ndarray]]:
        """Return the states after ``dt`` seconds of lab time.

        Parameters
        ----------
        state : dict
            States from :meth:`initial` or an earlier :meth:`advance`.
        dt : float
            Nonnegative time step in s.
        rng : numpy.random.Generator
            Random generator.
        """
        return {name: [process.advance(part, dt, rng) for process, part in zip(getattr(self, name), parts)]
                for name, parts in state.items()}

    def offsets(self, state: dict[str, list[np.ndarray]], qubits: int, lines: int) -> dict[str, np.ndarray]:
        """Return the summed offsets of each field.

        Parameters
        ----------
        state : dict
            States from :meth:`initial` or :meth:`advance`.
        qubits : int
            Number of drifting qubits.
        lines : int
            Number of drifting drive lines.
        """
        sizes = {"frequency": qubits, "amplitude": lines, "common_amplitude": 1, "t1": qubits}
        out = {}
        for name, size in sizes.items():
            total = np.zeros(size)
            for process, part in zip(getattr(self, name), state[name]):
                total = total + process.value(part)
            out[name] = total
        return out
