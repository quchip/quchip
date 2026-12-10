"""quchip.analysis: physics analysis tools.

Sub-modules
-----------
cross_resonance
    :func:`analyze_cr_susceptibility`: the dressed weak-drive ``IX`` and
    ``ZX`` response of one directed edge per unit of drive amplitude.
dispersive_readout
    :func:`analyze_dispersive_readout`: closed-form steady-state readout
    figures of merit (pointer states, SNR, assignment error, measurement
    dephasing) from a chip's dressed pulls and resonator linewidth.
effective_hamiltonian
    :func:`analyze_static_zz`: exact static ZZ between two devices plus its
    2nd-order SW virtual-pathway attribution. :func:`effective_hamiltonian`:
    the des-Cloizeaux effective Hamiltonian on a labeled computational
    subspace, with eigenvalues exactly the labeled dressed energies.
    :func:`effective_hamiltonian_between_states`: the same construction
    specialized to exactly two explicit bare states (e.g. a static exchange
    rate between two single-excitation states).

The continuous-wave response, :class:`~quchip.dynamics.vna.VNA` and
:class:`~quchip.dynamics.vna.PortTone`, is in :mod:`quchip.dynamics.vna`. Its
old path in this module gives it with a ``DeprecationWarning`` until quchip
0.7.0.
"""

from __future__ import annotations

from types import ModuleType
from typing import TYPE_CHECKING, Any

from quchip.analysis.cross_resonance import CRSusceptibilityResult, analyze_cr_susceptibility
from quchip.analysis.dispersive_readout import (
    DispersiveReadoutResult,
    analyze_dispersive_readout,
)
from quchip.analysis.effective_hamiltonian import (
    EffectiveHamiltonianResult,
    StaticZZResult,
    analyze_static_zz,
    effective_hamiltonian,
    effective_hamiltonian_between_states,
)
from quchip.utils.deprecation import warn_renamed

if TYPE_CHECKING:
    # The names that moved out of this module, for type checkers.
    from quchip.dynamics.vna import PortTone, VNA

__all__ = [
    "CRSusceptibilityResult",
    "DispersiveReadoutResult",
    "EffectiveHamiltonianResult",
    "StaticZZResult",
    "analyze_cr_susceptibility",
    "analyze_dispersive_readout",
    "analyze_static_zz",
    "effective_hamiltonian",
    "effective_hamiltonian_between_states",
    "PortTone",
    "VNA",
]


_MOVED_TO_DYNAMICS = frozenset({"PortTone", "VNA"})


def __getattr__(name: str) -> Any:
    """Return a name that moved to :mod:`quchip.dynamics.vna`, with a ``DeprecationWarning``."""
    new: ModuleType
    if name in _MOVED_TO_DYNAMICS:
        import quchip.dynamics.vna as new
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    warn_renamed(f"{__name__}.{name}", f"{new.__name__}.{name}", removal="0.7.0")
    return getattr(new, name)
