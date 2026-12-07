"""A chip that sets no approximation chooses it from its devices."""

import pickle
import warnings

import numpy as np
import pytest

from quchip import (AutoChoiceWarning, Capacitive, ChargeBasisTransmon, ChargeDrive, Chip, CosineCoefficient,
                    DuffingTransmon, EffectiveTerms, EigenbasisDevice, Exact, Fluxonium, PortNetwork, RWA, Resonator,
                    TimeDependentTerm)
from quchip.chip.effective import OperatorProjection

pytestmark = pytest.mark.unit


class UnevenTransmon(DuffingTransmon):
    """A custom device that states that its level index is not an excitation number."""

    levels_count_excitations = False


def _fluxonium():
    return Fluxonium(E_C=1.0, E_J=4.0, E_L=1.0, phi_ext=0.5, levels=4, num_basis=81, basis="eigen", label="f")


def _coupled_fluxonium(**chip_options):
    f, r = _fluxonium(), Resonator(freq=5.0, levels=3, label="r")
    return Chip([f, r], [Capacitive(f, r, g=0.05, label="fr")], **chip_options)


def _choice_warnings(action):
    """Return the result of ``action`` and the texts of its warnings about the approximation choice."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = action()
    return result, [str(item.message) for item in caught
                    if item.category is AutoChoiceWarning and "approximation" in str(item.message)]


def test_a_coupled_fluxonium_chip_uses_exact_and_warns_once():
    """The warning names the device type, the choice and the argument that sets it."""
    chip, texts = _choice_warnings(_coupled_fluxonium)
    assert isinstance(chip.approximation, Exact)
    assert len(texts) == 1
    assert all(part in texts[0] for part in ("Fluxonium", "Exact()", "Chip(approximation=...)"))


@pytest.mark.parametrize("approximation", [RWA(), Exact()])
def test_an_explicit_approximation_is_kept_without_a_warning(approximation):
    """An approximation that the user sets is used as given."""
    chip, texts = _choice_warnings(lambda: _coupled_fluxonium(approximation=approximation))
    assert chip.approximation == approximation
    assert texts == []


def test_chips_whose_levels_count_excitations_use_rwa_without_a_warning():
    """Fock devices and the charge-basis transmon keep the rotating-wave default."""
    def build():
        r = Resonator(freq=7.0, levels=3, label="r")
        duffing = DuffingTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="q")
        charge = ChargeBasisTransmon(E_C=0.25, E_J=12.5, levels=3, basis="eigen", label="c")
        return Chip([duffing, charge, r], [Capacitive(duffing, r, g=0.05), Capacitive(charge, r, g=0.05)])

    chip, texts = _choice_warnings(build)
    assert isinstance(chip.approximation, RWA)
    assert texts == []


def test_an_uncoupled_fluxonium_warns_with_its_first_drive_line():
    """A chip with nothing to filter is silent, and the first line that RWA() would filter brings the warning."""
    f = _fluxonium()
    chip, texts = _choice_warnings(lambda: Chip([f]))
    assert isinstance(chip.approximation, Exact)
    assert texts == []

    _, texts = _choice_warnings(lambda: chip.wire(ChargeDrive(f, label="xy")))
    assert len(texts) == 1
    _, texts = _choice_warnings(lambda: chip.wire(ChargeDrive(f, label="xy2")))
    assert texts == []


def test_a_port_network_brings_the_warning():
    """A port network attached at construction or later counts as something to filter."""
    def network_for(device):
        network = PortNetwork()
        network.port("line", target=device, rate=0.01)
        return network

    f = _fluxonium()
    _, texts = _choice_warnings(lambda: Chip([f], port_network=network_for(f)))
    assert len(texts) == 1

    g = _fluxonium()
    chip = Chip([g])
    _, texts = _choice_warnings(lambda: chip.connect_network(network_for(g)))
    assert len(texts) == 1


def test_effective_terms_bring_the_warning():
    """The coordinate map of effective terms spreads a device's own modulation over two devices, which RWA() filters."""
    class Modulated(UnevenTransmon):
        def time_terms(self, op, p):
            return (TimeDependentTerm(operator=op.n, coefficient=CosineCoefficient(0.2, 0.1)),)

    def build(**chip_options):
        q = Modulated(freq=5.0, anharmonicity=-0.2, levels=2, label="q")
        r = Resonator(freq=6.0, levels=2, label="r")
        mix = np.eye(4)
        mix[0, 0] = mix[3, 0] = mix[3, 3] = np.sqrt(0.5)
        mix[0, 3] = -np.sqrt(0.5)  # Rotates the bare products 00 and 11 into each other.
        projection = OperatorProjection(("q", "r"), (2, 2), ("q", "r"), (2, 2), mix)
        terms = EffectiveTerms(("q", "r"), (2, 2), np.zeros((4, 4)), projection=projection, label="map")
        return Chip([q, r], effective_terms=[terms], **chip_options)

    chip, texts = _choice_warnings(build)
    assert isinstance(chip.approximation, Exact)
    assert len(texts) == 1 and "Modulated" in texts[0]
    assert chip.resolve().dropped_terms == ()
    dropped = build(approximation=RWA()).resolve().dropped_terms
    assert {term.band_weights for term in dropped} == {(-1, -1), (1, 1)}


@pytest.mark.parametrize("copy", [lambda chip: chip.clone(), lambda chip: chip.with_params({"f.E_J": 4.1})])
def test_a_copy_of_a_silent_chip_warns_with_its_own_first_drive_line(copy):
    """A chip that has not warned hands the notice to its copy, and each of the two warns once."""
    chip = Chip([_fluxonium()])
    made, texts = _choice_warnings(lambda: copy(chip))
    assert isinstance(made.approximation, Exact)
    assert texts == []

    for owner in (made, chip):
        _, texts = _choice_warnings(lambda owner=owner: owner.wire(ChargeDrive(owner["f"], label="xy")))
        assert len(texts) == 1


def test_a_copy_without_the_device_says_that_it_keeps_its_source_choice():
    """A component of a partition names the device that it holds, or the source that made the choice."""
    chip = Chip([_fluxonium(), Resonator(freq=5.0, levels=3, label="r")])
    components = {component.chip.devices[0].label: component.chip for component in chip.partition().components}

    resonator_only = components["r"]
    assert isinstance(resonator_only.approximation, Exact)
    _, texts = _choice_warnings(lambda: resonator_only.wire(ChargeDrive(resonator_only["r"], label="xr")))
    assert len(texts) == 1
    assert "copied from" in texts[0] and "Fluxonium" in texts[0] and "holds a device" not in texts[0]

    fluxonium_only = components["f"]
    _, texts = _choice_warnings(lambda: fluxonium_only.wire(ChargeDrive(fluxonium_only["f"], label="xf")))
    assert len(texts) == 1 and "holds a device" in texts[0]


def test_copies_keep_the_choice_without_a_second_warning():
    """Clones, rebound copies, partitions, saved chips and pickles inherit the chosen approximation."""
    chip, _ = _choice_warnings(_coupled_fluxonium)

    def copies():
        return [chip.clone(), chip.with_params({"f.E_J": 4.1}), chip.with_space(None),
                *(component.chip for component in chip.partition().components),
                Chip.from_dict(chip.to_dict()), pickle.loads(pickle.dumps(chip))]

    made, texts = _choice_warnings(copies)
    assert len(made) == 6
    assert all(isinstance(copy.approximation, Exact) for copy in made)
    assert texts == []


def test_a_custom_device_states_that_its_levels_do_not_count_excitations():
    """The class attribute of a custom device selects Exact() in the same way."""
    def build():
        q = UnevenTransmon(freq=5.0, anharmonicity=-0.25, levels=3, label="q")
        r = Resonator(freq=7.0, levels=3, label="r")
        return Chip([q, r], [Capacitive(q, r, g=0.05)])

    chip, texts = _choice_warnings(build)
    assert isinstance(chip.approximation, Exact)
    assert len(texts) == 1 and "UnevenTransmon" in texts[0]


def test_a_frozen_eigenbasis_snapshot_selects_exact():
    """A snapshot of an arbitrary spectrum makes no claim about its level index."""
    def build():
        q = EigenbasisDevice([0.0, 5.0, 9.7], charge_operator=[[0, 1, 0.3], [1, 0, 1.4], [0.3, 1.4, 0]], label="q")
        r = Resonator(freq=7.0, levels=3, label="r")
        return Chip([q, r], [Capacitive(q, r, g=0.05)])

    chip, texts = _choice_warnings(build)
    assert isinstance(chip.approximation, Exact)
    assert len(texts) == 1 and "EigenbasisDevice" in texts[0]


def test_resolving_an_isolated_fluxonium_does_not_warn():
    """A device resolves on its own without a warning about the approximation."""
    _, texts = _choice_warnings(lambda: _fluxonium().resolve())
    assert texts == []
