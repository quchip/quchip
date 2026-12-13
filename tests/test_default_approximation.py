"""A chip on the default ``RWA()`` warns when it couples a device whose level index need not count excitations."""

import warnings

import pytest

from quchip import (AccuracyWarning, Capacitive, Chip, EigenbasisDevice, Fluxonium,
                    RWA, Resonator)

pytestmark = pytest.mark.unit


def _fluxonium():
    return Fluxonium(E_C=1.0, E_J=4.0, E_L=1.0, phi_ext=0.5, levels=4, num_basis=81, basis="eigen", label="f")


def _coupled_fluxonium(**chip_options):
    f, r = _fluxonium(), Resonator(freq=5.0, levels=3, label="r")
    return Chip([f, r], [Capacitive(f, r, g=0.05, label="fr")], **chip_options)


def _default_warnings(action):
    """Return the result of ``action`` and the texts of its warnings about the default approximation."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = action()
    return result, [str(item.message) for item in caught
                    if item.category is AccuracyWarning and "sets no approximation" in str(item.message)]


def test_a_coupled_fluxonium_chip_keeps_rwa_and_warns_once():
    """The warning names the device type, the default, and the two arguments that answer it."""
    chip, texts = _default_warnings(_coupled_fluxonium)
    assert chip.approximation == RWA()
    assert len(texts) == 1
    assert all(part in texts[0] for part in ("Fluxonium", "uses RWA()", "approximation=Exact()", "approximation=RWA()"))


def test_the_warning_as_an_error_leaves_a_coupling_unbound():
    """The chip warns before it binds a coupling that is defined by labels, so new devices can still take it."""
    coupling = Capacitive("f", "r", g=0.05, label="fr")

    def devices():
        return [_fluxonium(), Resonator(freq=5.0, levels=3, label="r")]

    for _ in range(2):
        with warnings.catch_warnings():
            warnings.simplefilter("error", AccuracyWarning)
            with pytest.raises(AccuracyWarning, match="sets no approximation"):
                Chip(devices(), [coupling])
    assert Chip(devices(), [coupling], approximation=RWA()).coupling("fr") is coupling


def test_a_frozen_eigenbasis_snapshot_warns():
    """A snapshot of an arbitrary spectrum makes no claim about its level index."""
    def build():
        q = EigenbasisDevice([0.0, 5.0, 9.7], charge_operator=[[0, 1, 0.3], [1, 0, 1.4], [0.3, 1.4, 0]], label="q")
        r = Resonator(freq=7.0, levels=3, label="r")
        return Chip([q, r], [Capacitive(q, r, g=0.05)])

    chip, texts = _default_warnings(build)
    assert chip.approximation == RWA()
    assert len(texts) == 1 and "EigenbasisDevice" in texts[0]
