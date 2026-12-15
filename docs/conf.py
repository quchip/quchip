"""Sphinx configuration for the quchip documentation site."""

import os
import sys

import quchip

sys.path.insert(0, os.path.abspath("_ext"))
sys.path.insert(0, os.path.abspath("../tools"))

from check_api_docs import REFERENCE_EXTRA_MODULES, reference_modules, reference_names  # noqa: E402

project = "quchip"
author = "Ibraheem AlYousef"
copyright = "2026, Ibraheem AlYousef"
release = quchip.__version__
version = release.split("+")[0]

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.intersphinx",
    "sphinx.ext.viewcode",
    "myst_parser",
    "sphinx_copybutton",
    "themed_images",
    "section_navigation",
    "page_redirects",
]

templates_path = ["_templates"]
exclude_patterns = ["_build"]

# -- Autodoc / autosummary ---------------------------------------------------

autosummary_generate = True
# The reference shows what a user calls: tools/check_api_docs.py lists the
# names, and a module or a module-level name that only quchip reads has no page.
REFERENCE_NAMES = reference_names()
autosummary_context = {
    "reference_modules": reference_modules(REFERENCE_NAMES),
    "member_modules": {module for module, names in REFERENCE_NAMES.items() if names} | set(REFERENCE_EXTRA_MODULES),
}
# The template enables members only for modules with their own public definitions.
autodoc_default_options = {
    "undoc-members": False,
    "show-inheritance": True,
}
autodoc_member_order = "bysource"
autodoc_typehints = "description"
# Add types to authored entries without inventing empty parameter tables for
# result records whose public fields are documented as attributes.
autodoc_typehints_description_target = "documented"
# The qutip-qip processor subclasses qutip-qip classes, and qutip-qip is an
# optional dependency that the docs build does not install.
autodoc_mock_imports = ["qutip_qip"]

napoleon_google_docstring = False
napoleon_numpy_docstring = True
napoleon_use_ivar = True

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "qutip": ("https://qutip.readthedocs.io/en/latest/", None),
}

# -- MyST --------------------------------------------------------------------

myst_enable_extensions = ["dollarmath", "amsmath", "colon_fence", "attrs_inline"]
myst_heading_anchors = 4

# Each module documents the names it defines, including those in __init__.py.
# Attribute sections use field lists so autodoc indexes each attribute once.
# Existing source-link and docstring cross-reference allowances remain below.
suppress_warnings = ["docutils", "ref.python", "myst.xref_missing", "ref.ref", "ref.footnote"]

# -- Moved pages -------------------------------------------------------------

# The old address of each moved page keeps working through a redirect page.
page_redirects = {
    "examples/hello-chip": "guides/pulses-and-readout",
    "guides/chip-transformations": "guides/model-reduction",
    "guides/choosing-a-backend": "reference/backends-and-solvers",
    "guides/continuous-measurement": "studies/continuous-measurement",
    "guides/defining-and-inspecting-a-chip": "get-started/first-chip",
    "guides/differentiability": "guides/gradients-and-fitting",
    "guides/dynamics-pulses-and-readout": "guides/pulses-and-readout",
    "guides/slh-networks": "studies/purcell-filter",
    "guides/statics-and-parameter-studies": "guides/spectra-and-sweeps",
}

# -- HTML --------------------------------------------------------------------

html_theme = "furo"
html_title = f"quchip {version}"
html_static_path = ["_static"]
html_css_files = ["figures.css", "navigation.css"]
html_favicon = "_static/favicon.png"
# Colors come from the quchip identity system (see the wordmark assets):
# ink #16181c / paper #fafbfc, #f2f4f6 / accent #c92f33 in light mode;
# text #f2f4f6 / background #14161a / coral #ef6661, hover #ff8a80 in dark mode.
html_theme_options = {
    "light_logo": "quchip-wordmark-light.png",
    "dark_logo": "quchip-wordmark-dark.png",
    "sidebar_hide_name": True,
    "light_css_variables": {
        "color-brand-primary": "#c92f33",
        "color-brand-content": "#c92f33",
        "color-link": "#c92f33",
        "color-link--visited": "#c92f33",
        "color-link--visited--hover": "#c92f33",
        "color-foreground-primary": "#16181c",
        "color-background-primary": "#fafbfc",
        "color-background-secondary": "#f2f4f6",
    },
    "dark_css_variables": {
        "color-brand-primary": "#ef6661",
        "color-brand-content": "#ef6661",
        "color-link": "#ef6661",
        "color-link--hover": "#ff8a80",
        "color-link--visited": "#ef6661",
        "color-link--visited--hover": "#ff8a80",
        "color-foreground-primary": "#f2f4f6",
        "color-background-primary": "#14161a",
        "color-background-secondary": "#101216",
    },
    "footer_icons": [
        {
            "name": "GitHub",
            "url": "https://github.com/quchip/quchip",
            "html": "",
            "class": "fa-brands fa-solid fa-github fa-2x",
        },
    ],
}
html_copy_source = False
html_show_sphinx = False


def skip_internal_member(app, what, name, obj, skip, options):
    """Leave out a module-level name that only quchip reads from a module that the reference shows."""
    names = REFERENCE_NAMES.get(getattr(obj, "__module__", None))
    if names is not None and getattr(obj, "__qualname__", None) == name and name not in names:
        return True
    return None


def setup(app):
    """Connect the filter of module members."""
    app.connect("autodoc-skip-member", skip_internal_member)
