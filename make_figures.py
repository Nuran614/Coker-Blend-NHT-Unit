# Redraws the figures from the files the notebook has saved, without running any notebook cell; the same function as
# notebook Cell 7. Edit src/visualization.py, then redraw the figures it affects:
#     python make_figures.py                  every figure whose input files exist
#     python make_figures.py --only 5 9 S3    selected figures
#     python make_figures.py --list           the figure keys

from __future__ import annotations

import argparse

from src.figure_pipeline import FIGURE_KEYS, draw_figures


def main() -> None:
    parser = argparse.ArgumentParser(description="Redraw the figures of the article from saved files.")
    parser.add_argument("--only", nargs="+", default=None, help="figure keys to draw (default: all)")
    parser.add_argument("--list", action="store_true", help="list the figure keys and exit")
    args = parser.parse_args()
    if args.list:
        for key, text in FIGURE_KEYS.items():
            print(f"{key:4s} {text}")
        return
    draw_figures(args.only)


if __name__ == "__main__":
    main()
