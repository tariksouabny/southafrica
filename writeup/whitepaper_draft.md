# Transfer of Controlled Vessel Passage Models Across South African Acoustic Recordings

*Earlier working draft. The completed paper is in [whitepaper.tex](whitepaper.tex).*

## Abstract

We evaluate whether models trained on controlled vessel-passage additions can recover the fraction of added energy in 15-minute underwater acoustic windows. We construct mixtures with known energy shares using South African hydrophone backgrounds and passage references. A non-negative matrix factorization model achieved a root mean squared error (RMSE) of 0.1328 on Bird Island mixtures with analytic additions. Its error increased to 0.3554 on Saldanha Bay mixtures made with recorded passages. Ridge regression trained on recorded-passage mixtures reached 0.1505 on that holdout and 0.2663 on the challenge's public split. The Saldanha Bay evaluation held out backgrounds and passage recordings while using the same short-clip mixture procedure. A separate timing experiment showed that changing the duration of the added energy increased error even when its total share stayed fixed. The results quantify transfer across controlled mixtures and motivate evaluation on unaugmented South African recordings.

## Acoustic data and target

The challenge provides unlabelled, approximately minute-resolution acoustic band levels from ten South African monitoring sites. We represent a window using 15 consecutive minutes and 25 base-10 third-octave bands with nominal centres from 31.6 Hz to 7.94 kHz. The field archive retains the recorders' export clock and dB convention. We group measurements by recorder, floor timestamps to minute slots, and form non-overlapping quarter-hour windows. We exclude ambiguous recorder minutes and observations shorter than 55 seconds. A window enters the mixture benchmark when at least 80% of its minute-band cells contain finite readings. The observed-cell mask accompanies each window. [Challenge data](https://zindi.world/competitions/french-embassy-underwater-vessel-noise-challenge/data) · [Acoustic archive data dictionary](../data/raw/South_African_Real_Acoustics/DATA_DICTIONARY.md)

Let $M$ contain the observed minute-band cells. We convert background band levels $L_{tf}$ to relative linear energy $B_{tf}=10^{L_{tf}/10}$ and add the scaled contribution $A_{tf}$ on those cells. The target is the fraction of observed mixture energy supplied by the controlled addition.

$$
y = \frac{\sum_{(t,f)\in M} A_{tf}}
         {\sum_{(t,f)\in M}(B_{tf}+A_{tf})}
$$

The model receives the mixture in dB with its missing cells preserved. A target of zero denotes zero deliberately added energy. Sound already present in the recordings, including naturally occurring vessel sound, enters the background term. [Challenge evaluation](https://zindi.world/competitions/french-embassy-underwater-vessel-noise-challenge)

## Model fitting and evaluation

The first benchmark uses 1,200 measured background windows from Durban, Cape Recife, and Sea Point. We mix in artificial time-frequency profiles in linear energy and calculate their shares from the known components. The 500 Bird Island development windows use separate backgrounds and independently drawn profiles from the same generator.

Non-negative matrix factorization (NMF) learns six background basis spectra and four addition basis spectra from the known training components. At inference, we fit non-negative coefficients to the observed bands using the fixed bases. We sum the fitted addition and mixture contributions over those bands, then weight each minute's share by its measured energy. Ridge uses 52 features capturing per-band medians and ranges, adjacent-minute changes, and observed coverage. Its median imputer and standardizer are fitted on training features, with a Ridge penalty of 10. [NMF benchmark](../notebooks/04d_nmf_source_separation.ipynb) · [Frozen Bird Island run](../models/nmf_bird_island_v1/run.json)

The second benchmark uses 20-second waveform clips from HearMyShip V1, which publishes recorded vessel transits from a Croatian coastal channel. We integrate one-second Hann power spectra into the 25 bands and place each clip once within one minute slot. We scale its relative energy to prescribed shares spanning zero to 0.70. The reference can contain ambient sound, so its known contribution includes the full added clip. The study uses the provider's public WAV downloads and records their identities, source dates, URLs, and checksums. The dataset record lists CC0 1.0. [HearMyShip dataset paper](https://fulir.irb.hr/9664/) · [Dataset licence and version](https://api.datacite.org/dois/10.57760/sciencedb.13099)

| Recorded-passage evaluation | Backgrounds | Windows | Passage references |
| --- | --- | ---: | --- |
| Grouped development | New Durban periods, Fish Hoek, and Riy Banks across 72 two-hour blocks | 327 | 16 clips from four recording dates |
| Final holdout | Saldanha Bay across 24 two-hour blocks | 142 | Eight clips from two reserved recording dates |

The unchanged NMF and Ridge checkpoints are applied to the recorded development set first. We then compare a small NMF component-count sweep, blends, and Ridge variants using four development folds. Each fold holds out background blocks and a HearMyShip recording date. Recorded Ridge was selected by mean fold RMSE and fitted on all recorded development mixtures before opening the final holdout. A separate logistic regression estimates evidence of a controlled addition. All fitting and model selection use local mixtures. The challenge test windows enter the frozen inference pipeline. [Validation notebook](../notebooks/05_validation_error_analysis.ipynb) · [Grouped results](../outputs/validation/refinement_scores.csv) · [Final holdout provenance](../outputs/validation/final_holdout/run.json)

## Share estimation results

| Method | Bird Island analytic development RMSE | Recorded development RMSE | Saldanha Bay holdout RMSE | Public challenge RMSE |
| --- | ---: | ---: | ---: | ---: |
| Analytic training mean | 0.2497 | 0.2513 | 0.2501 | |
| NMF with analytic training additions | 0.1328 | 0.2561 | 0.3554 | |
| Ridge fitted on analytic mixtures | 0.1618 | 0.2474 | 0.2499 | |
| Ridge fitted on recorded mixtures | | 0.1485 | 0.1505 | 0.2663 |

The recorded development result for Recorded Ridge pools the out-of-fold predictions. Its mean fold RMSE was 0.1467. The two holdout recording dates gave RMSEs of 0.1630 and 0.1364. Those values describe variation across two dated recording groups. The 142 mixtures reuse eight recordings and therefore carry less independent information than 142 separate transit observations. The public result is for the first submission, with a corresponding leaderboard score of 0.7337. [Development scores](../outputs/validation/recorded_scores.csv) · [Final holdout scores](../outputs/validation/final_holdout/scores.csv) · [Holdout error groups](../outputs/validation/final_holdout/grouped_errors.csv)

NMF's largest recorded development error was a Fish Hoek window with zero added energy and a predicted share of 0.897. Across the recorded development set, NMF overestimated zero and weak additions on average. The evidence classifier's grouped development AUC was 0.9985 and its public AUC was 0.5364. The evidence output measures detection of the controlled addition. The leaderboard ranks the share prediction. [Error slices](../outputs/validation/grouped_errors.csv) · [Case heatmaps](../outputs/validation/recorded_error_heatmaps.png) · [Scoring rules](https://zindi.world/competitions/french-embassy-underwater-vessel-noise-challenge/discussions/35822)

![True and predicted added shares by background cohort for the unchanged NMF and Ridge models](../outputs/validation/recorded_true_vs_predicted.png)

*Figure 1. Predictions of the unchanged NMF and Ridge checkpoints on the 327 recorded-passage development mixtures. Colour denotes the background cohort. The diagonal shows equality between known and predicted shares.*

## Sensitivity to the timing of additions

We redistributed each recorded clip's band-energy profile over more minute slots in the recorded development mixtures. We kept the background, mask, input passage spectrum, and true energy share fixed. A triangular weight sequence was centred around the original placement and shifted into the window when it reached an edge. We rescaled the redistributed energy after applying the original mask. Within each development fold, we fitted Ridge on one-slot mixtures from the other three folds and evaluated the same model across placements in the held-out fold.

Grouped RMSE rose from 0.1485 for one nominal minute slot to 0.1709 for five and 0.1809 for nine. This experiment identifies sensitivity to temporal concentration in our controlled mixtures. The supplied challenge starter describes passage components derived from Ocean Networks Canada recordings and variation in trajectories and relative acoustic channels. Our single-slot training procedure sampled a narrower range of additions. [Recorded mixture implementation](../src/acoustic_validation.py) · [Supplied starter and source notes](../notebooks/maritime_starter_notebook.ipynb)

## Field analyses for the final write-up

The remaining evidence concerns unaugmented South African recordings. The field analysis will use released sites or periods held out from fitting and adaptation. Each case should align the measured band levels, the frozen model output, and a simple received-energy baseline. A common-band energy measure can serve as that baseline when band coverage is comparable. The full evaluated sample will provide coverage and summary statistics alongside selected weak-signal, interference, and missing-data cases. Any vessel-specific interpretation will depend on independent evidence with verified time and location alignment.

The activity map will show site observations in the periods actually sampled. It will report a defined relative acoustic measure, the model score as a separate quantity, the number of observed windows, and uncertainty across recorder or day blocks. Station-coordinate uncertainty and the unverified export-clock alignment affect spatial and temporal interpretation. Absolute pressure claims require calibration. [Research write-up requirements](https://zindi.world/competitions/french-embassy-underwater-vessel-noise-challenge)

## Reproducibility

The code at commit `a1a6be3` includes the mixture generator, validation notebook, split definitions, and frozen inference entry point. The original experiment archive records seed 42, input checksums, per-window targets and predictions, basis spectra, and dependency versions. The recorded evaluation uses seed 20261128, with a separate seed 20261129 for the final holdout. The runs used Python 3.14.6, NumPy 2.5.5, pandas 3.1.1, SciPy 1.18.1, and scikit-learn 1.9.1. [Frozen baseline manifest](../models/nmf_bird_island_v1/run.json) · [Recorded evaluation settings](../outputs/validation/evaluation.json) · [Submission model manifest](../models/recorded_ridge_submission_v1/run.json)
