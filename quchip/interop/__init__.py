"""Third-party model interoperability: the ModelMapping base class and its registry.

This package is the library-agnostic foundation for converting circuit-QED
models to and from quchip devices. Concrete mappings for specific libraries
(for example scqubits) are in sibling modules and import both sides.
"""
# This module never imports both sides.

from __future__ import annotations

from quchip.interop.base import ModelMapping, export_object, import_object, source_key
from quchip.interop.eigenbasis import EigenbasisDevice

__all__ = ["EigenbasisDevice", "ModelMapping", "export_object", "import_object", "source_key"]
