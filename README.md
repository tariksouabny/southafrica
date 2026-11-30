# Vessel-passage energy in South African hydrophone recordings

How well can a model identify the acoustic energy from a vessel passage when it sees only fifteen minutes of band levels? The South African archive provides real hydrophone backgrounds without verified labels for individual sound sources. We add passage references to measured backgrounds in linear energy, calculate the added share on the observed cells, and test how well models recover that share from the mixture alone. The field study then compares the frozen model with measured sound at two unused sites. [Challenge overview and data](https://zindi.world/competitions/french-embassy-underwater-vessel-noise-challenge)

The full [LaTeX whitepaper](writeup/whitepaper.tex) describes the split design, the public submission, and the field cases and controls.

## What we found

| Model | Bird Island, analytic additions | Recorded development | Saldanha Bay, recorded holdout | Public challenge |
| --- | ---: | ---: | ---: | ---: |
| Analytic training mean | 0.2497 | 0.2513 | 0.2501 | — |
| Analytic NMF | **0.1328** | 0.2561 | 0.3554 | — |
| Analytic Ridge | 0.1618 | 0.2474 | 0.2499 | — |
| Recorded Ridge | — | **0.1485** | **0.1505** | 0.2663 |

*Share RMSE, where lower is better. The Recorded Ridge development result pools four folds that hold out both background blocks and passage recording dates. The public result is from the first submission.*

The 500 Bird Island targets came from known analytic additions. Non-negative matrix factorization (NMF) fit that construction well, then overestimated weak and zero additions when the source spectra came from recordings. Training Ridge with recorded HearMyShip passages improved transfer to the 142-window Saldanha Bay holdout. The public leaderboard score was **0.7337** on the challenge's `1 − RMSE` scale. In a paired development experiment, spreading the same added energy across nine minute slots raised Ridge RMSE from 0.1485 to 0.1809. That experiment shows sensitivity to passage timing. The public scores alone leave the causes of the larger transfer gap unresolved. [Challenge evaluation](https://zindi.world/competitions/french-embassy-underwater-vessel-noise-challenge)

![Share RMSE for the analytic benchmark, recorded development, held-out Saldanha Bay, and the public challenge, with paired Ridge errors by addition duration](writeup/figures/benchmark_transfer.png)

## What the field recordings show

We applied the frozen models to 1,910 unaugmented windows from four held-out recorders at Richards Bay and St Francis. The map shows candidate site coordinates and sampled days. The monthly measurements are in export dB relative to each recorder's median. Ridge responses depend on the acoustic patterns and coverage it learned from controlled mixtures. Over 1,579 complete field windows, shuffling minutes changed its share output by a median absolute 0.006. Removing five minutes changed it by 0.111. The archive supports comparisons with measured relative sound levels. Quantifying natural vessel contributions would require independent source evidence and verified calibration and clock alignment.

![South African coastline with Richards Bay and St Francis, sampled recorder-day counts, monthly relative acoustic levels, and Ridge responses](writeup/figures/field_activity.png)

## Start here

- [Data audit](notebooks/01_data_audit.ipynb) checks the archive's timestamps, duration, bands, and finite coverage. Its local data dictionary is at `data/raw/South_African_Real_Acoustics/DATA_DICTIONARY.md`.
- [Acoustic exploration](notebooks/02_acoustic_exploration.ipynb) shows how gaps appear in complete and incomplete 15-minute windows.
- [Grouped validation](notebooks/05_validation_error_analysis.ipynb) compares the frozen analytic baselines, inspects errors, and selects the recorded-passage model. The [model notebooks](notebooks/) include Ridge, histogram gradient boosting, a temporal CNN, and NMF.

## Reproduce the paper

Obtain the South African acoustic archive through the challenge Data tab and extract it to `data/raw/South_African_Real_Acoustics/`. HearMyShip V1 clips are retrieved from the provider. The [recording manifests](writeup/inputs/hearmyship/) pin the URLs, group assignments, WAV checksums, and CC0 1.0 rights record. The map coastline is Natural Earth's public-domain 1:110m dataset, version 5.1.2. [Challenge archive](https://zindi.world/competitions/french-embassy-underwater-vessel-noise-challenge/data) · [HearMyShip V1 licence](https://api.datacite.org/dois/10.57760.sciencedb.13099) · [Natural Earth coastline](https://www.naturalearthdata.com/downloads/110m-physical-vectors/110m-coastline/)

From the repository root in PowerShell, set up the environment and build the grouped development scores. The commands pin the main packages used in the paper.

```powershell
py -3.14 -m venv .venv
$acousticPython = '.\.venv\Scripts\python.exe'
& $acousticPython -m pip install -r requirements.txt `
    numpy==2.5.5 pandas==3.1.1 pyarrow==26.0.1 scipy==1.18.1 `
    scikit-learn==1.9.1 matplotlib==3.11.2 joblib==1.6.0 threadpoolctl==3.8.0
& $acousticPython -m ipykernel install --prefix .venv --name southafrica

& $acousticPython -m src.freeze_nmf
& $acousticPython -m src.fetch_hearmyship
New-Item -ItemType Directory -Force -Path 'outputs/validation' | Out-Null
& $acousticPython -m nbconvert --to notebook --execute `
    --ExecutePreprocessor.kernel_name=southafrica --ExecutePreprocessor.timeout=600 `
    --output-dir=outputs/validation notebooks/05_validation_error_analysis.ipynb
```

After model selection, score the reserved split and generate the field report.

```powershell
& $acousticPython -m src.final_validation --download
& $acousticPython -m src.final_validation
& $acousticPython -m src.prepare_recorded_submission

New-Item -ItemType Directory -Force -Path 'data/external/natural_earth' | Out-Null
Invoke-WebRequest `
    -Uri 'https://raw.githubusercontent.com/nvkelso/natural-earth-vector/v5.1.2/geojson/ne_110m_coastline.geojson' `
    -OutFile 'data/external/natural_earth/ne_110m_coastline.geojson'
& $acousticPython -m src.writeup_benchmarks
& $acousticPython -m src.field_analysis
```

With Tectonic installed, build the PDF from the repository root.

```powershell
tectonic --outdir outputs/writeup writeup/whitepaper.tex
```

The PDF, measured case plots, field window identifiers, and run manifests are generated under `outputs/writeup/`. The benchmark and map previews live in `writeup/figures/`. The raw archive and fitted models are local inputs. The competition `Test.csv` is reserved for frozen submission inference via [the inference module](src/recorded_submission.py). Every paper analysis can run without that CSV.
