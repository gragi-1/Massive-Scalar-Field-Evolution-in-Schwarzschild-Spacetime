# Massive Scalar Field Evolution in Schwarzschild Spacetime

PDE course project on the massive Klein–Gordon equation. We validate the
centered scheme in flat spacetime, then measure the oscillation and decay of
a scalar field around a Schwarzschild black hole. The rotation plot estimates
the superradiance threshold from the measured frequencies.

- The Spanish LaTeX report is in `report/`.
- The periodic solver and two simulation scripts are in `src/`.
- Tables and figures used in the report are in `results/`.

Run these commands from the repository root in PowerShell.

    python -m venv .venv
    .venv\Scripts\python -m pip install -r requirements.txt
    .venv\Scripts\python src\run_flat_validation.py
    .venv\Scripts\python src\run_schwarzschild.py
    .\report\compilar.ps1

The flat script also accepts `--animate`. The report can be compiled with
pdfLaTeX and Biber using the versioned tables and figures.

The local `submission/` folder groups the compiled report, the three Python
files and `requirements.txt`. Run the scripts there with the same commands,
omitting `src\` from the paths.
