# Redraws the figures from the files the notebook has saved, without running any notebook cell; the same function as
# notebook Cell 7. Edit src/visualization.py, then redraw the figures it affects:
#     python make_figures.py                  every figure whose input files exist
#     python make_figures.py --only 5 9 S3    selected figures
#     python make_figures.py --list           the figure keys
#     python make_figures.py --png report/figures   also write PNG copies there

from __future__ import annotations

import argparse
import os
from pathlib import Path

from src.figure_pipeline import FIGURE_KEYS, draw_figures


def main() -> None:
    os.chdir(Path(__file__).resolve().parent)   # paths in src/config.py are relative to the repository root
    parser = argparse.ArgumentParser(description="Redraw the figures of the article from saved files.")
    parser.add_argument("--only", nargs="+", default=None, help="figure keys to draw (default: all)")
    parser.add_argument("--list", action="store_true", help="list the figure keys and exit")
    parser.add_argument("--png", default=None, help="folder for PNG copies of the figures")
    args = parser.parse_args()
    if args.list:
        for key, text in FIGURE_KEYS.items():
            print(f"{key:4s} {text}")
        return
    draw_figures(args.only, png_dir=args.png)


if __name__ == "__main__":
    main()
