#!/usr/bin/env python3
"""Compare the redrawn figures in reproduced/figures/ with the committed copies in figures/.

PDF bytes differ between runs (creation date, embedded font subsets), so the panels are
rendered with pdftoppm (poppler) at 300 dpi and compared pixel by pixel. Without pdftoppm the
check is skipped.

Usage: python check_figures.py [reproduced/figures]
"""
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image, ImageChops

ROOT = Path(__file__).resolve().parent


def render(pdf, out):
    subprocess.run(["pdftoppm", "-r", "300", "-png", "-singlefile", str(pdf), str(out)], check=True)
    return Image.open(str(out) + ".png").convert("RGB")


def main(new_dir):
    new_dir = Path(new_dir)
    if shutil.which("pdftoppm") is None:
        print("pdftoppm not found; figure comparison skipped")
        return
    bad = 0
    with tempfile.TemporaryDirectory() as tmp:
        for ref in sorted((ROOT / "figures").rglob("*.pdf")):
            rel = ref.relative_to(ROOT / "figures")
            new = new_dir / rel
            if not new.exists():
                print(f"{rel}: not redrawn"); bad += 1; continue
            a = render(ref, Path(tmp) / "a")
            b = render(new, Path(tmp) / "b")
            same = a.size == b.size and ImageChops.difference(a, b).getbbox() is None
            print(f"{rel}: {'pixel-identical' if same else 'DIFFERS'} at 300 dpi ({a.size[0]}x{a.size[1]})")
            bad += not same
    if bad:
        sys.exit(1)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ROOT / "reproduced/figures")
