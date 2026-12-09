"""Derive the published variants of each light SVG under docs/images.

Draw each figure once with the light quchip colors. This script and the
docs build use ``theme_svg()`` to write ``<name>-dark.svg`` and report colors
outside the palette. The script renders a PDF for each figure that a page
links as a PDF.

The script also generates dark PNGs and refreshes the README images in
``docs/_static/readme``. The current README shows the light figures and
wordmark on white cards. Earlier releases still link to the dark PNGs.

``rsvg-convert`` output differs between runs, so the script renders a PDF or
dark PNG only when its light SVG differs from ``HEAD``, is untracked, or has
no rendered file yet. ``--force`` renders every one.

    python3 tools/theme_figures.py            # all figures
    python3 tools/theme_figures.py clear_iq   # one stem
    python3 tools/theme_figures.py --force    # render every PDF and PNG
"""

from __future__ import annotations

import argparse
import io
import re
import shutil
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
IMAGES = ROOT / "docs" / "images"
README_IMAGES = ROOT / "docs" / "_static" / "readme"
WORDMARK = ROOT / "docs" / "_static" / "quchip-wordmark-light.png"

# light token -> dark token (quchip identity, tokens/quchip.tokens.json)
TOKENS = {
    "#16181c": "#f2f4f6",  # ink
    "#c92f33": "#ef6661",  # accent
    "#246fa8": "#4e8fc4",  # blue
    "#50565a": "#9fa6aa",  # muted
    "#6d7277": "#85919a",  # soft
    "#9aa0a8": "#6d7277",  # faded
    "#dbdee1": "#22272b",  # line
    "#e7eaee": "#2e3437",  # grid
    "#f2f4f6": "#1b1e24",  # panel -> card
    "#ffffff": "#14161a",  # white surfaces -> paper
    "#fafbfc": "#14161a",  # paper
}
HEX_RE = re.compile(r"#(?:[0-9a-fA-F]{6}|[0-9a-fA-F]{3})\b")
PDF_LINK_RE = re.compile(r"images/([\w-]+)\.pdf\b")


def _expand(color: str) -> str:
    color = color.lower()
    if len(color) == 4:
        color = "#" + "".join(2 * c for c in color[1:])
    return color


def theme_svg(source: Path) -> tuple[Path, set[str]]:
    """Update the dark SVG if its content changed and report colors outside the palette."""
    text = source.read_text(encoding="utf-8")
    unknown: set[str] = set()

    def swap(match: re.Match[str]) -> str:
        color = _expand(match.group(0))
        if color in TOKENS:
            return TOKENS[color]
        unknown.add(color)
        return color

    themed = HEX_RE.sub(swap, text)
    target = source.with_name(f"{source.stem}-dark.svg")
    if not target.exists() or target.read_text(encoding="utf-8") != themed:
        target.write_text(themed, encoding="utf-8")
    return target, unknown


def _matches_head(path: Path) -> bool:
    """Return whether ``path`` is tracked and identical to its ``HEAD`` version."""
    try:
        tracked = subprocess.run(["git", "ls-files", "--error-unmatch", str(path)], cwd=ROOT, capture_output=True)
        if tracked.returncode != 0:
            return False
        diff = subprocess.run(["git", "diff", "--quiet", "HEAD", "--", str(path)], cwd=ROOT)
    except FileNotFoundError:
        return False
    return diff.returncode == 0


def linked_pdfs() -> set[str]:
    """Return the stems whose PDF a page of the docs or the examples links."""
    pages = [*(ROOT / "docs").rglob("*.md"), *(ROOT / "examples").glob("*.md")]
    return {
        stem
        for page in pages
        if "_build" not in page.parts
        for stem in PDF_LINK_RE.findall(page.read_text(encoding="utf-8"))
    }


def render_pdf(svg: Path) -> Path | None:
    if shutil.which("rsvg-convert") is None:
        return None
    target = svg.with_suffix(".pdf")
    subprocess.run(["rsvg-convert", "-f", "pdf", "-o", str(target), str(svg)], check=True)
    return target


def render_png(svg: Path, reference_png: Path) -> Path | None:
    if shutil.which("rsvg-convert") is None:
        return None
    width = subprocess.run(
        ["sips", "-g", "pixelWidth", str(reference_png)], capture_output=True, text=True, check=True,
    ).stdout.split()[-1]
    target = svg.with_suffix(".png")
    subprocess.run(["rsvg-convert", "-w", width, "-o", str(target), str(svg)], check=True)
    return target


def publish_readme_pair(light_png: Path) -> list[str]:
    """Copy a README pair to ``docs/_static/readme`` where it differs, and return the copied names."""
    copied = []
    for source in (light_png, light_png.with_name(f"{light_png.stem}-dark.png")):
        target = README_IMAGES / source.name
        if source.exists() and (not target.exists() or target.read_bytes() != source.read_bytes()):
            shutil.copyfile(source, target)
            copied.append(target.name)
    return copied


def publish_wordmark_card() -> str | None:
    """Write the light wordmark on a white card for the README, and return its name when it changed."""
    mark = Image.open(WORDMARK).convert("RGBA")
    margin_x, margin_y, radius = 59, 30, 24
    card = Image.new("RGBA", (mark.width + 2 * margin_x, mark.height + 2 * margin_y), (255, 255, 255, 0))
    ImageDraw.Draw(card).rounded_rectangle((0, 0, card.width - 1, card.height - 1), radius=radius, fill="#ffffff")
    card.alpha_composite(mark, (margin_x, margin_y))
    buffer = io.BytesIO()
    card.save(buffer, format="PNG", optimize=True)
    target = README_IMAGES / "quchip-wordmark.png"
    if target.exists() and target.read_bytes() == buffer.getvalue():
        return None
    target.write_bytes(buffer.getvalue())
    return target.name


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stems", nargs="*", help="figure stems (default: every light SVG)")
    parser.add_argument("--force", action="store_true", help="render PDFs and PNGs even when the SVG matches HEAD")
    args = parser.parse_args()
    sources = (
        [IMAGES / f"{stem}.svg" for stem in args.stems]
        if args.stems
        else sorted(path for path in IMAGES.glob("*.svg") if not path.stem.endswith("-dark"))
    )
    pdf_stems = linked_pdfs()
    status = 0
    wordmark = publish_wordmark_card()
    if wordmark:
        print(f"README wordmark: {wordmark}")
    for source in sources:
        if not source.exists():
            print(f"missing: {source}", file=sys.stderr)
            status = 1
            continue
        target, unknown = theme_svg(source)
        line = f"{source.name} -> {target.name}"
        unchanged = not args.force and _matches_head(source)
        if source.stem in pdf_stems:
            if unchanged and source.with_suffix(".pdf").exists():
                line += " (SVG matches HEAD: PDF kept)"
            else:
                pdf = render_pdf(source)
                line += f" + {pdf.name}" if pdf else " (rsvg-convert missing: no PDF)"
        light_png = source.with_suffix(".png")
        if light_png.exists():
            if unchanged and target.with_suffix(".png").exists():
                line += " (dark PNG kept)"
            else:
                png = render_png(target, light_png)
                line += f" + {png.name}" if png else " (rsvg-convert missing: no dark PNG)"
            copied = publish_readme_pair(light_png)
            if copied:
                line += f" (README copies: {', '.join(copied)})"
        print(line)
        if unknown:
            print(f"  off-palette colors: {', '.join(sorted(unknown))}", file=sys.stderr)
            status = 1
    return status


if __name__ == "__main__":
    raise SystemExit(main())
