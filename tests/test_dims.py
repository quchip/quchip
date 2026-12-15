"""Dimension normalization requires shape information."""

import pytest

from quchip.algebra.dims import normalize_dims_from_list


pytestmark = pytest.mark.unit


def test_missing_dims_without_fallback_raises():
    """Dimensions cannot be inferred without a fallback."""
    with pytest.raises(ValueError):
        normalize_dims_from_list(None, fallback=None)
