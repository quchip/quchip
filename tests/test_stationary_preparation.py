"""Stationary queries share native preparation within one captured calculation."""


import pytest

from quchip import Chip, Port, PortNetwork, Resonator, VNA


@pytest.mark.parametrize("backend", ["qutip", "dynamiqs"])
def test_stationary_preparation_rejects_different_operating_points(backend):
    chip = Chip([Resonator(freq=6.0, levels=3, label="r", T1=20.0)], backend=backend, frame="rotating")
    engine = chip.resolve()
    prepared = chip.backend.prepare_stationary(engine)
    changed = chip.with_params({"r.T1": 30.0}).resolve()
    with pytest.raises(ValueError, match="different backend or operating point"):
        chip.backend.prepare_stationary(changed, prepared=prepared)
    other = type(chip.backend)()
    with pytest.raises(ValueError, match="different backend or operating point"):
        other.prepare_stationary(engine, prepared=prepared)


@pytest.mark.validation
@pytest.mark.parametrize("route", ["steady", "linear", "full"])
def test_requested_conditioning_survives_jit_then_eager_access(route):
    import jax

    r = Resonator(freq=6.0, levels=3, label="r", T1=20.0)
    port = Port(r, rate=0.03, label="p")
    chip = Chip([r], port_network=PortNetwork.from_ports([port]), backend="dynamiqs", frame="rotating")
    result = chip.steadystate() if route == "steady" else VNA(chip, ports=[port]).sweep(
        [6.01], options={} if route == "full" else None,
    )

    def read():
        return result.condition_number if route == "steady" else result.diagnostics[0]["condition_number"]

    compiled = jax.jit(read)()
    assert read() == pytest.approx(float(compiled), rel=1e-10)
