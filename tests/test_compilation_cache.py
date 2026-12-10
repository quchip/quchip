"""enable_compilation_cache() points JAX at an on-disk cache and returns its directory."""

from __future__ import annotations

import jax
import pytest

import quchip

pytestmark = pytest.mark.unit

_OPTIONS = (
    "jax_compilation_cache_dir",
    "jax_persistent_cache_min_compile_time_secs",
    "jax_persistent_cache_min_entry_size_bytes",
)


@pytest.fixture
def restored_cache_config():
    """Restore the JAX cache options that the test changes."""
    saved = {name: getattr(jax.config, name) for name in _OPTIONS}
    yield
    for name, value in saved.items():
        jax.config.update(name, value)


def test_cache_defaults_to_the_user_cache_home(tmp_path, monkeypatch, restored_cache_config):
    """Without a path, the cache goes to quchip/jax under XDG_CACHE_HOME, which the call creates."""
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    path = quchip.enable_compilation_cache()
    assert path == str(tmp_path / "quchip" / "jax")
    assert (tmp_path / "quchip" / "jax").is_dir()
    assert jax.config.jax_compilation_cache_dir == path
    assert jax.config.jax_persistent_cache_min_compile_time_secs == 0.01
    assert jax.config.jax_persistent_cache_min_entry_size_bytes == 0


def test_cache_takes_a_relative_path_and_a_compile_time(tmp_path, monkeypatch, restored_cache_config):
    """A relative path resolves against the working directory, and the compile-time threshold reaches JAX."""
    monkeypatch.chdir(tmp_path)
    path = quchip.enable_compilation_cache("cache", min_compile_time_secs=0.5)
    assert path == str(tmp_path.resolve() / "cache")
    assert jax.config.jax_compilation_cache_dir == path
    assert jax.config.jax_persistent_cache_min_compile_time_secs == 0.5
