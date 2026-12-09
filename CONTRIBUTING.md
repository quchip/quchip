# Contributing to quchip

Contributions from scientists and developers are welcome, including bug reports, physics discrepancies, documentation corrections, and code changes. Open a GitHub Issue for a concrete problem or model request, and use GitHub Discussions for open-ended questions.

## Development setup

quchip requires Python 3.11 or newer.

```bash
git clone https://github.com/quchip/quchip.git
cd quchip
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip
python3 -m pip install -e '.[dev,test]'
```

The `test` extra installs QuTiP, dynamiqs, Matplotlib, pyvis and scqubits.
For qutip-qip tests, use Python 3.12 and the revision in the
[gate-set guide](docs/guides/gate-sets.md#run-qutip-qip-circuits).
CI runs lint and type checks on Python 3.11. To reproduce that environment,
use Python 3.11 and append `-c ci-constraints-3.11.txt` to the final command.

To check the documentation from the repository root, run

```bash
python3 -m pip install -e '.[dev,test,docs]'
python3 tools/check_api_docs.py
python3 -m sphinx -b html -W --keep-going -d docs/_build/doctrees docs docs/_build/html
```

The core-only lane runs the test modules of `tests/core_only.txt` in an install with no extra, as the `core-only` CI job does:

```bash
python3 -m venv .venv-core
.venv-core/bin/python -m pip install -e . pytest
grep -Ev '^(#|$)' tests/core_only.txt | xargs .venv-core/bin/python -m pytest -m "unit or e2e"
```

## Tests

Each PR that adds a feature must include new or extended `unit` and/or `e2e`
tests for the added behavior. A PR that adds physics must also add or extend
tests in `validation`. These tests must use an independent numerical
reference, an analytic limit, or a convergence check suited to the claim. Keep
a cheap, representative physics check in the daily suites. Assert physical
quantities and meaningful tolerances. Execution, output shape, or a finite
gradient alone does not show correctness.

During development, use the two daily suites:

```bash
python -m pytest -m unit
python -m pytest -m e2e
```

`unit` checks small deterministic components and the guarantees of the API. `e2e` covers
integration workflows and physics, including every physics sentinel. On a
developer machine, aim for under 30 seconds for units and 3–5 minutes for
E2E, as runtime targets rather than guarantees across machines or optional
dependencies. To inspect regressions, use `--durations=20`. To limit runaway
checks, CI stops the unit and core-only steps after two minutes each and
the E2E step after 15 minutes. Both daily suites run on draft pull requests
that change code.

Expensive gradients, convergence studies, full guide replays, and exhaustive
checks stay in `validation`. The pre-merge job allows 20 minutes for this
suite. Run it separately or run all tests with the following commands.

```bash
python -m pytest -m validation --durations=20
python -m pytest
```

The `validation` suite replays the guide notebooks. The `release` suite
replays the three studies and compares their text with the saved outputs.
The studies take several minutes, and
neither CI nor `python -m pytest` runs it. Run it before a release, as
[Releases](#releases) describes:

```bash
python -m pytest -m release --durations=10
```

Validation runs in one pytest process, even in pre-merge CI. Measure
changes with the sequential validation command above, because parallel wall time does not
show that a suite is cheaper. Five minutes is the target, not a measured CI
guarantee. When you decrease repeated setup or solver work, keep
independent numerical references, failure paths, and statistical sample
sizes.

Each collected test belongs to exactly one of these suites. Mark small test
modules with `pytestmark = pytest.mark.unit`, expensive functions with
`@pytest.mark.validation`, and checks that run only before a release with
`@pytest.mark.release`. For an expensive parameter value, use
`pytest.param(value, marks=pytest.mark.validation)`. Unmarked tests go into
`e2e`, so new tests run in PR CI by default. Conflicting suite markers cause
collection to fail. Keep meaningful cheap checks. Select validation
candidates by cost and coverage overlap, but keep representative numerical
oracles in E2E. Coverage overlap alone does not show that two tests check the
same assertion.

The location markers `core`, `physics_sentinel`, `extended`, and `examples`
stay available for focused work, but they carry no runtime budget.

### CI and merging

| Event | Checks |
| --- | --- |
| PR opened or updated | Lint/types, then separate `unit` and `e2e` runs on Python 3.11 and 3.12 with every extra, and qutip-qip from a pinned revision on 3.12. The `core-only` job runs `tests/core_only.txt` and a check of a plain `pip install .` with no extra |
| PR marked ready for review, or updated while ready | `validation` on Python 3.11 |
| Push to `main` | Relevant docs build/deployment; no repeated test or benchmark run |
| Manual pre-merge run | `validation` on Python 3.11 |
| Manual benchmark run | Closed-system ladder or conditional-response suite against the selected comparison ref |
| Weekly dependency canary | `unit` and `e2e` on Python 3.11 and 3.12 with fresh dependencies, and once more with scqubits 4.x |

Open new PRs as drafts (`gh pr create --draft`). Drafts run the fast checks,
and marking a PR ready for review starts validation. While the PR is ready,
each new push reruns validation for the updated commit. If you change the PR
back to draft, a running validation workflow stops.

Together, the required fast and pre-merge checks cover the full suite, and they
do not repeat the fast tests on Python 3.11. Documentation, workflow changes, and
release metadata use lightweight validation. Source changes, tests, executable
examples (including Markdown), tooling, and repository rules must use test lanes.
If the change list is unreadable, classification fails.

The required `pre-merge full suite` check skips validation for drafts and
lightweight changes, and it keeps its name for branch protection. Manual dispatch
always runs validation on the selected ref, but scheduled dependency checks
do not.

The `main` ruleset requires the PR branch to include the current `main`
before merging. Its configuration is recorded in
[`.github/rulesets/main.json`](https://github.com/quchip/quchip/blob/main/.github/rulesets/main.json). A change to this
file does not update GitHub automatically, and an administrator must apply it to
ruleset `21738854` before merging the workflow changes that remove
post-merge test runs. Existing PRs keep the required check names.

Tests that need dynamiqs use the `optional_backend` marker and call `pytest.importorskip("dynamiqs")`, so they skip cleanly when dynamiqs is not available.

Test public behavior and physical invariants, not implementation details. A behavior-preserving refactor should not require mechanical test edits. See [Change-Detector Tests Considered Harmful](https://testing.googleblog.com/2015/01/testing-on-toilet-change-detector-tests.html).

Before opening a pull request, run:

```bash
python -m pytest -m unit
python -m pytest -m e2e
ruff check .
python -m mypy quchip tests/typing/external_declarative_models.py
```

During physics development, run new or changed validation tests locally.
When the PR is ready to merge, run the complete validation suite by marking
it ready for review or via a manual pre-merge run, as described above.

Ruff uses a 120-character line limit. Each test has a one-line docstring that states the invariant under test.

A docstring describes a parameter once, at the call that a user reads. A name
that a user calls has a NumPy-style docstring with an imperative summary that
ends with a period. Such a name is a root export, a public member of an object
that a user holds, a name that the [extension guide](docs/extensions.md) uses,
or a type that one of these returns. Document every parameter of its
constructors, functions and methods, including keyword-only and inherited
arguments. Where applicable, give accepted forms, defaults, units, allowed
choices or ranges, and the meaning of `None`. Expand forwarded options or link
to the documentation that defines them. Keep descriptions short. Put equations
and derivations in `Notes`, with primary physics references. Describe result
attributes and return values with shapes, axis order, and units.

A name that only quchip calls has a summary line. It has further lines only
where they state what the code does not show: a unit, a shape, a frame, a sign,
a factor of 2π, a validity limit or a reference. Leave out a parameter block
that repeats the names and types of the signature. Before a derivation or a
convention leaves a docstring, make sure that `PHYSICS.md` holds it.

An override inherits the docstring of the method that it overrides, so write
none when it behaves as that method describes. An override that differs keeps
a full docstring, since a docstring on an override hides the inherited
parameter block from `help()` and from the API reference. A backend states its
differences for the inherited methods in its class docstring.

The API reference shows the names that `tools/check_api_docs.py` lists: the
exports of the root and of the user packages, the types that public calls
return, the quchip base classes of these, and the names that their docstrings
link to. A module-level name that only quchip calls has no entry, and a module
without a user name has no page, as most modules of `quchip.engine`,
`quchip.algebra`, `quchip.backend` and `quchip.utils`.

With the docs extra installed, run `python tools/check_api_docs.py`. It finds
missing descriptions and obsolete parameter names on the names that the
reference shows, apart from the linked names that it lists, and examines
structure only. Review numerical conventions and references against the
implementation, then inspect rendered API pages. A successful Sphinx build
alone does not show completeness. The `docs` extra installs the `dynamiqs` and
`viz` extras, and the docs job installs `.[docs]` with the constraint file, so
it can build the complete reference with warnings treated as errors.

## Examples and notebooks

The [guides](docs/guides/index.md) and [cookbook](docs/cookbook.md) explain how to use quchip, including model construction, parameter changes, sweeps and result interpretation. Use the same workflows in contributed examples. [Writing examples](docs/contribute/writing-examples.md) covers organization, figures and numerical checks.

Readable Jupytext Markdown is the canonical source. Commit its executed `.ipynb` partner with the `python3` kernel, identical code cells, and inspected outputs. Use standard fenced Python cells, not percent-format scripts.

Notebook outputs stay in the executed `.ipynb`. Save only figures selected for the website under `docs/images/`, and only when that folder exists, so that a downloaded notebook also runs outside the repository. Include the canonical Markdown from its page under `docs/guides/` or `docs/studies/`, and link the notebook there. Figures load `docs/_static/quchip.mplstyle` and save a single light `.svg`. Then `python3 tools/theme_figures.py` derives the `-dark.svg` variant, a `.pdf` for each figure that a page links as a PDF, and the README `-dark.png` variants, and rejects colors outside the palette. Git holds no `-dark.svg` file, because the docs build writes each one from its light file. It also copies each README pair to `docs/_static/readme/`, where the README links to it. `python3 tools/overview_figure.py` redraws the overview figure of the README and the documentation front page from the models of three guides and the fluxonium study. `python3 tools/readme_figures.py` redraws the figures of the README example from the README's own code. `tools/model_figure.tex` is the TikZ source of the README's model figure, and its header gives the build commands.

After editing the Markdown, run the following from the repository root.
Set `name` to the example stem. The synchronization tool copies the
notebook's printed output into the Markdown and removes any duplicate
output blocks that Jupytext copied into the notebook.

```bash
name=spectra-and-sweeps
jupytext --sync "examples/$name.md"
jupyter nbconvert --to notebook --execute --inplace \
  --ExecutePreprocessor.timeout=900 \
  --ExecutePreprocessor.record_timing=False \
  "examples/$name.ipynb"
python3 tools/sync_example_outputs.py "$name"
python3 tools/sync_example_outputs.py --check "$name"
jupytext --to md --test-strict "examples/$name.ipynb"
```

Check the Git diff and inspect the executed notebook. Setup cells should
stay silent. Each intended figure should appear once. Compare the Markdown
and notebook text, then run the focused example test and the project
checks above.

Re-execute each notebook whose printed results your change alters. The `validation` suite executes the guide notebooks again and compares their textual outputs with the committed ones. The study notebooks download data or run long solves, so the `release` suite executes them before each release.

Guides without a notebook are Markdown pages under `docs/` that show each printed result in an `Output:` block. After a change, refresh their output and figures with `python3 tools/execute_markdown.py docs/guides/<name>.md`. The `validation` suite executes these pages again and compares the output.

## Physics conventions

Before you change Hamiltonians, frames, approximations, observables, dissipation, or solver assembly, read [PHYSICS.md](https://github.com/quchip/quchip/blob/main/PHYSICS.md).

- Use ordinary GHz for frequencies and energies, ns for time, and mK for temperature.
- Keep traced paths compatible with JAX. Do not call `float()`, `int()`, or `bool()` on traced values, and do not branch on traced values with Python. Use `jax.numpy` and JAX control flow.
- State approximations, omitted terms, and validity regimes through the approximation that the model defines and through `physics_notes()`.
- Use derived tolerances based on an analytic limit, truncation error, solver convergence, an independent calculation, or a cited reference. State the basis next to the assertion. Never tune a tolerance only to make a test pass.

## Pull requests

Keep pull requests small and focused. Explain the physical or user-visible change, include tests for changed behavior, and update the applicable documentation.

Before you start a large change or add a device, coupling, drive, envelope, or noise model, open an issue. Include the model Hamiltonian, assumptions, intended use, and a reference when available, so that contributors can agree on the scope before implementation.

## Releases

setuptools-scm derives the package version from the latest `v*` tag. A tagged
commit builds that version, and a later commit builds a development version,
such as `0.5.1.dev3+g1234abc`. A checkout without tags, such as a shallow
clone, builds `0.1.dev...`, so workflows that build or install the package use
`fetch-depth: 0`. A source tree that is not installed reports `0+unknown`.
Tag the release commit on `main`, so that later commits on `main` descend from
the tag.

Keep release notes in `CHANGELOG.md` under `## [version] - YYYY-MM-DD`.
Each entry has two parts:

1. `### 0.x series highlights`: a short cumulative overview of the main
   capabilities the feature series introduced. While quchip is pre-1.0, a new
   series starts at `0.x.0` (for example, 0.4.0). Copy the overview into later
   patch releases. Update it only for substantial additions. Describe these as
   series capabilities so that older features do not appear new in the current
   patch.
2. `### Changes since <previous release>`: changes since the immediately
   preceding published tag, with a full comparison link. Use the following
   `####` categories in this order, and omit empty categories: Changes and
   migration, New features, Fixes, Performance, Compatibility, Documentation and
   examples, Development. At the first release of a series, the overview
   summarizes the features that this part gives in detail. Later patches keep
   the overview and list only their own changes here.

Write one short bullet for each user-visible outcome, with a PR link. Combine
related implementation changes. Start the series overview with new scientific
capabilities, such as solvers and device models. Where applicable, state
supported equations, backends, and experimental limits. Keep internal
refactors and CI details brief in Development. Performance claims require
measured evidence.

Changes to defaults, approximations, units, signs, initial states, or tolerances
must explain the old and new behavior and each necessary user action, even when
signatures do not change. Intentional changes to documented behavior go in
Changes and migration. Fixes describe the affected case and the correction, and
flag numerical consequences. Deprecations identify the replacement and the
planned removal release. Keep migration steps in the release entry, unless a
longer guide is necessary.

Before you mark the release PR ready for review, run `python -m pytest -m release`.
If a notebook fails, find the change that moved its output and confirm that it
is intended, then re-execute and commit the notebook.

Before you tag, review the full change set since the previous published tag.
Move `Unreleased` into the dated entry, and run
`python tools/release_notes.py <version>` to inspect the release body. The docs
include the changelog, and after the tag workflow publishes to PyPI it uses the
same section for GitHub. Do not keep separate copies.

For editorial corrections after publication, merge the changelog update and
regenerate the GitHub release body with the same command. Then verify both the
published release and the deployed docs. Do not change the published tag and
package. Code changes require a new release.

## Policies

- There is no CLA or DCO. When you open a pull request, you agree that your contribution is supplied under the project's license.
- If you used AI assistance, disclose it in the pull request description. The contributor stays accountable for every claim and change.
- Be respectful and constructive in issues, discussions, and reviews. See [CODE_OF_CONDUCT.md](https://github.com/quchip/quchip/blob/main/CODE_OF_CONDUCT.md).
