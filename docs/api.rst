API reference
=============

Look up a name in the :ref:`alphabetical index <genindex>` or browse the
:ref:`Python modules <py-modindex>`.

* Define a :class:`~quchip.chip.chip.Chip` and its
  :class:`~quchip.chip.port_network.PortNetwork`.
* Follow energy levels with :class:`~quchip.sweep.SpectrumSweep`.
* Schedule pulses with :class:`~quchip.control.sequence.QuantumSequence`
  and inspect the :class:`~quchip.results.results.SimulationResult`.
* Compute a stationary state with :func:`~quchip.dynamics.steady_state.steadystate`
  or sweep the probe frequency with :meth:`VNA.sweep <quchip.dynamics.vna.VNA.sweep>`.
* Calibrate gates with :class:`~quchip.gateset.gateset.PulseGateSet`.
* Fit chip parameters with :func:`~quchip.inverse_design.fit.fit_a_dress`.

.. rubric:: Package overview

.. autosummary::
   :toctree: generated
   :template: autosummary/module.rst
   :recursive:

   quchip
