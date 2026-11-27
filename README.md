# South African Acoustics

The project estimates the fraction of measured energy from a controlled vessel-passage addition in a 15-minute window. Each window has 25 frequency bands. The submission pairs `share_added_vessel` with a diagnostic `score_added_vessel`. The supplied starter describes ranking by `1 − RMSE` on the energy fraction.

## Start here

1. Read the archive's notes on timestamps, observation duration, band levels, and quality fields. [Data dictionary](data/raw/South_African_Real_Acoustics/DATA_DICTIONARY.md)
2. Open the audit notebook in VS Code and select the existing `.venv` Python kernel. Run all cells with Sea Point selected. The first cell prints the interpreter path. [01 Data audit](notebooks/01_data_audit.ipynb)
3. Review the recorder cadence, short observations, and finite band coverage. Then run the exploration notebook to build two 15×25 Sea Point windows and compare the complete window with one that crosses a recording gap. The notebook saves the heatmap to `outputs/figures/sea_point_windows.png`. [02 Acoustic exploration](notebooks/02_acoustic_exploration.ipynb)

The audit uses pandas and PyArrow from the project environment. On a fresh setup, run these commands in PowerShell from the project root.

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Project layout

| Location | Purpose |
| --- | --- |
| `data/raw/` | Original acoustic archive and challenge CSVs |
| `data/external/` | Permitted vessel references and their source and licence records |
| `data/processed/` | Derived windows, masks, and training mixtures |
| `notebooks/` | Data audit, exploration, and the supplied submission starter |
| `src/` | Reusable windowing, feature, training, and inference code |
| `models/` | Saved models and preprocessing settings |
| `outputs/` | Figures, experiment results, and submissions |

The supplied starter reads `data/raw/Test.csv` and `data/raw/SampleSubmission.csv` and writes `outputs/submission.csv`. Place the official `SampleSubmission.csv` in `data/raw/` before running the starter. [Submission starter](notebooks/maritime_starter_notebook.ipynb)

## Roadmap

1. **Audit the measurements.** Start with one site and extend the audit to the other stations. Use DuckDB for cross-site summaries and metadata joins as the audit grows.
2. **Build and plot windows.** Use the export timestamps within each recorder to place measurements on a minute grid. Keep gaps missing, store an observed-cell mask, and keep bands in ascending frequency order. Start exploration in `02_acoustic_exploration.ipynb`.
3. **Construct labelled mixtures.** In `03_training_mixtures.ipynb`, partition background sites or time blocks and vessel-passage references before mixing. Keep overlapping windows together and generate examples separately within each partition. Add the reference in linear energy, include cases with zero addition, and record sources, masks, scales, targets, and seeds.
4. **Compare models and diagnose errors.** In `04_modeling.ipynb`, compare a constant, simple regression, and CatBoost by RMSE. Evaluate on held-out backgrounds and passage references, and track results by coverage and addition strength.
5. **Reproduce inference and submission.** Move stable code into `src/`, save model and preprocessing settings, and reserve `Test.csv` for inference. Verify both outputs against the official sample's IDs, columns, and prediction bounds.
