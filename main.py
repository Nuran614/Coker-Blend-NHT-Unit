# One entry point for the repository. Each task runs on its own, so drawing figures never touches HYSYS.
#     python main.py        menu
#     python main.py 3      run task 3 directly
# The HYSYS tasks start WINCOM.py or HYSYS_RESIM.py in a separate process; they need Windows, Aspen HYSYS and pywin32,
# and are refused elsewhere, so the other tasks work on macOS and Linux.

from __future__ import annotations

import os
import platform
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def run_script(*args: str) -> int:
    return subprocess.run([sys.executable, *args], cwd=ROOT).returncode


def windows_only(script: str) -> int:
    if platform.system() != "Windows":
        print(f"{script} drives Aspen HYSYS through COM (pywin32) and runs only on Windows with HYSYS installed.\n"
              f"The saved outputs of this step are already in data/ and reports_methodology/.")
        return 1
    return run_script(script)


def draw_figures() -> None:
    from src.figure_pipeline import draw_figures as draw
    draw()


def build_report() -> None:
    from src.report import build_report as build
    build()


TASKS = {
    "1": ("Run the tests", lambda: run_script("-m", "pytest", "tests/", "-q")),
    "2": ("Draw the article figures (PDF in manuscript/figures/; rewrites figure_provenance.json)", draw_figures),
    "3": ("Build the report with PNG figures (report/REPORT.md; also redraws the PDFs)", build_report),
    "4": ("Convert HYSYS re-simulation output to results (data/hysys_validation_raw.csv)",
          lambda: run_script("analysis/hysys_validation_results.py")),
    "5": ("HYSYS: generate the dataset (WINCOM.py, Windows only; overwrites data/hysys_dataset.csv)",
          lambda: windows_only("WINCOM.py")),
    "6": ("HYSYS: re-simulate the optima (HYSYS_RESIM.py, Windows only; overwrites data/hysys_validation_raw.csv)",
          lambda: windows_only("HYSYS_RESIM.py")),
}


def main() -> None:
    os.chdir(ROOT)   # all paths in src/config.py are relative to the repository root
    choice = sys.argv[1] if len(sys.argv) > 1 else None
    if choice is None:
        print("Coker-blend NHT unit. The training and optimisation pipeline is ML.ipynb (open it in Jupyter).\n")
        for key, (label, _) in TASKS.items():
            print(f"  {key}. {label}")
        print("  q. Quit")
        choice = input("\nChoose a task: ").strip()
    if choice.lower() == "q":
        return
    if choice not in TASKS:
        sys.exit(f"Unknown task {choice!r}; choose one of {', '.join(TASKS)}.")
    sys.exit(TASKS[choice][1]() or 0)


if __name__ == "__main__":
    main()
