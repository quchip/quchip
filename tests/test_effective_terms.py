"""Retained operators use the ordinary chip compilation and ownership paths."""


import numpy as np
import pytest

from quchip import RWA, Chip, DuffingTransmon, EffectiveTerms, CollapseChannel


def _devices():
    return [
        DuffingTransmon(freq=5 + i, anharmonicity=-0.2, levels=2, label=label)
        for i, label in enumerate(("a", "b", "c"))
    ]


def test_effective_channel_with_unequal_total_changes_needs_the_lab_frame():
    """Bands that change the total excitation number differently share one phase only in the lab frame."""
    lowering = np.array([[0.0, 1.0], [0.0, 0.0]])
    jump = np.kron(lowering, np.eye(2)) + np.kron(np.eye(2), lowering.T)
    terms = EffectiveTerms(("a", "b"), (2, 2), np.zeros((4, 4)), channels=(CollapseChannel(jump, 0.03, "mixed"),))
    chip = Chip(_devices()[:2], effective_terms=[terms])
    with pytest.raises(ValueError, match=r'no nonzero common frame gives them one phase\. Use frame="lab"'):
        chip.resolve(frame=5.0)
    chip.resolve(frame="lab")


def test_effective_terms_validate_loaded_shapes_and_graph_membership():
    terms = EffectiveTerms(("a",), (2,), np.diag([0.0, 0.1]))
    with pytest.raises(ValueError, match="unknown devices"):
        Chip([_devices()[1]], effective_terms=[terms])
    data = terms.to_dict()
    data["dims"] = [3]
    with pytest.raises(ValueError, match="shape"):
        EffectiveTerms.from_dict(data)
    channel = CollapseChannel(np.eye(2), float("nan"), "bad")
    with pytest.raises(ValueError, match="must be finite"):
        EffectiveTerms(("a",), (2,), np.zeros((2, 2)), (channel,))


@pytest.mark.parametrize("backend", ["qutip", "dynamiqs"])
def test_common_frame_keeps_a_band_with_cancelling_level_weights_static(backend):
    """Level changes that cancel in a common frame give a static term, not a round-off carrier."""
    devices = [DuffingTransmon(freq=5.1 + 0.1 * i, anharmonicity=-0.2, levels=4, label=label)
               for i, label in enumerate(("a", "b", "c"))]
    dims = (4, 4, 4)
    # Column minus row level changes (3, -1, -2): summed one device at a time,
    # 3*5.2 - 5.2 - 2*5.2 leaves 1.8e-15 GHz in floating point.
    row, column = np.ravel_multi_index((0, 1, 2), dims), np.ravel_multi_index((3, 0, 0), dims)
    hamiltonian = np.zeros((64, 64))
    hamiltonian[row, column] = hamiltonian[column, row] = 0.01
    chip = Chip(devices, frame=5.2, approximation=RWA(), backend=backend,
                effective_terms=[EffectiveTerms(("a", "b", "c"), dims, hamiltonian, label="retained")])

    resolved = chip.resolve()

    assert not resolved.slh.H.dynamic_terms
    static = np.asarray(resolved.hamiltonian().matrix(backend=chip.backend))
    np.testing.assert_allclose(static[row, column], 0.01, atol=1e-15)
