"""The guides, studies and front page show output that a fresh execution reproduces."""

from __future__ import annotations

import contextlib
import importlib.util
import re
import shutil
import subprocess
import sys
import warnings
from copy import copy as shallow_copy
from pathlib import Path

import jupytext
import matplotlib
import nbformat
import numpy as np
import pytest
from matplotlib import font_manager, style
from nbconvert.preprocessors import ExecutePreprocessor

from tools.execute_markdown import execute_page
from tools.readme_figures import readme_example
from tools.sync_example_outputs import DEFAULT_PAIRS, GUIDE_PAIRS, render_cell_outputs


matplotlib.use("Agg")

ROOT = Path(__file__).resolve().parents[2]
# An imaginary unit after a number stays in the template, so real and imaginary values stay distinct.
NUMBER_RE = re.compile(
    r"(?<![A-Za-z_])[-+]?(?:(?:\d+\.\d*)|(?:\.\d+)|(?:\d+))"
    r"(?:[eE][-+]?\d+)?(?=j(?![A-Za-z_])|(?![A-Za-z_]))"
)
GUIDE_OUTPUT_RTOL = 1e-10
# Two hertz for GHz-valued receipts, below the guide's displayed precision.
GUIDE_OUTPUT_ATOL = 2e-9
DYNAMIQS_NOTEBOOKS = {"gradients-and-fitting", "fluxonium-spectroscopy"}
LOCAL_PATH_RE = re.compile(r"/Users/|/home/|/private/|/tmp/|[A-Za-z]:\\|site-packages")
README_FIGURE_RE = re.compile(r"https://docs\.quchip\.org/_static/readme/([\w.-]+\.png)")


@pytest.fixture
def guide_workspace(tmp_path):
    """Keep rendered guide figures outside the checkout with the same relative paths."""
    for directory in ("examples", "docs/images", "docs/_static"):
        (tmp_path / directory).mkdir(parents=True, exist_ok=True)
    shutil.copyfile(ROOT / "docs/_static/quchip.mplstyle", tmp_path / "docs/_static/quchip.mplstyle")
    return tmp_path


def _assert_output_matches(actual: str, expected: str | None, where: str = "") -> None:
    """Compare guide output exactly except for numerical solver roundoff."""
    actual = actual.strip()
    expected = (expected or "").strip()
    assert NUMBER_RE.sub("<number>", actual) == NUMBER_RE.sub("<number>", expected), where

    actual_numbers = np.array([float(value) for value in NUMBER_RE.findall(actual)])
    expected_numbers = np.array([float(value) for value in NUMBER_RE.findall(expected)])
    np.testing.assert_allclose(
        actual_numbers,
        expected_numbers,
        rtol=GUIDE_OUTPUT_RTOL,
        atol=GUIDE_OUTPUT_ATOL,
        err_msg=where,
    )


def _run_opening_example(path: str, workspace: Path) -> dict[str, object]:
    notebook = jupytext.read(ROOT / path)
    namespace: dict[str, object] = {"__name__": "__guide_example__"}
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="FigureCanvasAgg is non-interactive")
        with contextlib.chdir(workspace / "examples"):
            started = False
            for cell in notebook.cells:
                if cell.cell_type == "code":
                    started = True
                    exec(compile(cell.source, str(ROOT / path), "exec"), namespace)
                elif started and ("\n## " in "\n" + cell.source or "```{figure}" in cell.source):
                    break
    return namespace


@pytest.mark.examples
def test_statics_guide_starts_with_a_small_declaration(guide_workspace) -> None:
    """The opening statics example reads one declared chip before sweeping it."""
    example = _run_opening_example("examples/spectra-and-sweeps.md", guide_workspace)
    assert tuple(device.label for device in example["chip"].devices) == ("q1", "q2", "bus")
    assert float(example["chip"].freq("q1")) > 5.0


@pytest.mark.examples
def test_measurement_guide_matches_the_linear_cavity_response(guide_workspace) -> None:
    """The declared readout reproduces the coherent-state occupation and measurement dephasing."""
    example = _run_opening_example("examples/continuous-measurement.md", guide_workspace)
    kappa, detuning = example["kappa"], 2 * np.pi * 0.002
    denominator = (kappa / 2) ** 2 + detuning ** 2
    photons = (np.pi * example["amplitude"]) ** 2 / denominator
    dephasing = 2 * kappa * detuning ** 2 * photons / denominator
    # Ten times the default relative integration tolerance; cavity truncation is negligible at nbar < 0.2.
    np.testing.assert_allclose([example["nbar"], example["gamma"]], [photons, dephasing], rtol=1e-5)


def test_committed_markdown_contains_current_notebook_outputs() -> None:
    """Every canonical Markdown guide contains outputs from its executed pair."""
    check = subprocess.run(
        [sys.executable, "tools/sync_example_outputs.py", "--check"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert check.returncode == 0, check.stdout + check.stderr
    for stem in DEFAULT_PAIRS:
        assert "<!-- executed-output:start -->" in (ROOT / "examples" / f"{stem}.md").read_text(encoding="utf-8")


def test_committed_notebooks_show_no_warnings_or_local_paths() -> None:
    """A warning prints the path of its source file, so its output differs between machines."""
    for stem in DEFAULT_PAIRS:
        notebook = nbformat.read(ROOT / "examples" / f"{stem}.ipynb", as_version=4)
        for index, cell in enumerate((cell for cell in notebook.cells if cell.cell_type == "code"), start=1):
            stderr = "".join(
                "".join(output.get("text", "")) for output in cell.outputs if output.get("name") == "stderr"
            )
            assert not stderr, f"{stem} code cell {index} writes to stderr:\n{stderr}"
            rendered = render_cell_outputs(cell)
            assert LOCAL_PATH_RE.search(rendered) is None, f"{stem} code cell {index} shows a local path"


def test_docs_style_finds_a_font_that_ships_with_matplotlib(caplog) -> None:
    """A font warning would enter the output of every replayed plot cell on a machine without STIX Two Text."""
    manager = shallow_copy(font_manager.fontManager)
    shipped = Path(matplotlib.get_data_path())
    manager.ttflist = [font for font in manager.ttflist if shipped in Path(font.fname).parents]
    with style.context(ROOT / "docs/_static/quchip.mplstyle"), caplog.at_level("WARNING", "matplotlib.font_manager"):
        manager.findfont(font_manager.FontProperties(family=matplotlib.rcParams["font.family"]))
    assert [record.getMessage() for record in caplog.records if record.name == "matplotlib.font_manager"] == []


def test_rendered_output_does_not_depend_on_stream_flushes() -> None:
    """The kernel can split one printed text into several stream outputs."""
    text = ["K = 1: 8.9e-04\n", "K = 2: 2.7e-06\n"]
    split = nbformat.v4.new_code_cell(outputs=[nbformat.v4.new_output("stream", text=line) for line in text])
    whole = nbformat.v4.new_code_cell(outputs=[nbformat.v4.new_output("stream", text="".join(text))])
    assert render_cell_outputs(split) == render_cell_outputs(whole)


def test_readme_example_gives_the_values_of_its_figures() -> None:
    """The README chip gives the splitting, reflection dips and final population of its figures."""
    example = readme_example(derivatives=False)
    chip, qubit, readout = (example[name] for name in ("chip", "qubit", "readout"))
    transitions, probe = np.asarray(example["transitions"]), np.asarray(example["probe"])
    reflection = [np.abs(np.asarray(example["s11"][level])) for level in (0, 1)]
    # The qubit and the readout cross with a splitting of 2g.
    np.testing.assert_allclose(np.min(transitions[:, 1] - transitions[:, 0]), 2 * 0.060, rtol=1e-9)
    # The two dips are one dispersive shift apart, to within a step of the probe grid.
    dips = [probe[trace.argmin()] for trace in reflection]
    assert abs(dips[1] - dips[0] - float(chip.dispersive_shift(qubit, readout))) < probe[1] - probe[0]
    # When these values change, redraw the README figures with tools/readme_figures.py.
    np.testing.assert_allclose([trace.min() for trace in reflection], [0.87265122, 0.86078585], rtol=1e-6)
    np.testing.assert_allclose(float(example["result"].population(qubit, 1)[-1]), 0.96685224, rtol=1e-6)


@pytest.mark.validation
def test_readme_derivatives_match_central_differences() -> None:
    """The README derivatives equal central differences of its three predictions."""
    pytest.importorskip("dynamiqs")
    example = readme_example()
    predictions, slopes = example["predictions"], np.asarray(example["slopes"])
    # A 0.1 MHz step keeps the third-order error and the roundoff of the resonance below 1e-5.
    coupling, step = 0.060, 1e-4
    difference = (np.asarray(predictions(coupling + step)) - np.asarray(predictions(coupling - step))) / (2 * step)
    np.testing.assert_allclose(difference, slopes, rtol=1e-4)
    # When these values change, redraw the README figures with tools/readme_figures.py.
    np.testing.assert_allclose(slopes, [-0.018901626, -148100.29, 0.21824544], rtol=1e-4)


def test_readme_figures_are_current_copies_of_the_docs_figures() -> None:
    """The README links to copies in docs/_static/readme, which tools/theme_figures.py refreshes."""
    published = ROOT / "docs" / "_static" / "readme"
    linked = README_FIGURE_RE.findall((ROOT / "README.md").read_text(encoding="utf-8"))
    assert linked
    for name in linked:
        assert (published / name).exists(), f"the README links to a missing figure: {name}"
    for copy in sorted(published.glob("*.png")):
        source = ROOT / "docs" / "images" / copy.name
        if source.exists():
            assert copy.read_bytes() == source.read_bytes(), f"{copy.name} differs from docs/images"


PAGES = [
    pytest.param("index", marks=pytest.mark.e2e),
    pytest.param("get-started/first-simulation", marks=pytest.mark.e2e),
    *(
        pytest.param(page, marks=pytest.mark.validation)
        for page in (
            "get-started/first-chip",
            "guides/steady-state-and-vna",
            "guides/gate-sets",
            "guides/resonance-fluorescence",
            "guides/scqubits",
            "studies/purcell-filter",
        )
    ),
]


@pytest.mark.examples
@pytest.mark.parametrize("page", PAGES)
def test_page_outputs_match_a_fresh_execution(page: str, guide_workspace) -> None:
    """Pages without a notebook execute their checks and reproduce their shown output."""
    if page == "guides/scqubits":
        pytest.importorskip("scqubits")
    path = ROOT / "docs" / f"{page}.md"
    if page == "guides/gate-sets" and importlib.util.find_spec("qutip_qip") is None:
        # The last section needs qutip-qip, which needs Python 3.12, so the page runs up to it.
        text = path.read_text(encoding="utf-8").split("## Run qutip-qip circuits")[0]
        path = guide_workspace / "gate-sets.md"
        path.write_text(text, encoding="utf-8")
    executed = execute_page(path, guide_workspace / "docs" / "images")
    assert executed, "the page must contain executable examples"
    for index, (block, printed) in enumerate(executed, start=1):
        _assert_output_matches(printed, block["text"], f"{page}, Python block {index}")


@pytest.mark.examples
@pytest.mark.parametrize(
    "stem",
    [
        pytest.param(stem, marks=[
            pytest.mark.validation if stem in GUIDE_PAIRS else pytest.mark.release,
            *([pytest.mark.optional_backend] if stem in DYNAMIQS_NOTEBOOKS else []),
        ])
        for stem in DEFAULT_PAIRS
    ],
)
def test_notebook_outputs_match_a_fresh_execution(stem: str, guide_workspace) -> None:
    """Each notebook executes again and reproduces the textual outputs that its page shows.

    The guide notebooks run in validation. The studies download data or run long solves, so
    they run in the release suite.
    """
    if stem in DYNAMIQS_NOTEBOOKS:
        pytest.importorskip("dynamiqs")
    path = ROOT / "examples" / f"{stem}.ipynb"
    committed = nbformat.read(path, as_version=4)
    fresh = nbformat.read(path, as_version=4)
    # The same execution as the documented `jupyter nbconvert --execute` command.
    ExecutePreprocessor(timeout=900, kernel_name="python3").preprocess(
        fresh, {"metadata": {"path": str(guide_workspace / "examples")}},
    )

    committed_cells = [cell for cell in committed.cells if cell.cell_type == "code"]
    fresh_cells = [cell for cell in fresh.cells if cell.cell_type == "code"]
    for index, (committed_cell, fresh_cell) in enumerate(zip(committed_cells, fresh_cells, strict=True), start=1):
        _assert_output_matches(
            render_cell_outputs(fresh_cell), render_cell_outputs(committed_cell), f"{stem}, code cell {index}"
        )
