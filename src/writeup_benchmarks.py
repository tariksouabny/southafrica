"""Reproduce the paired timing experiment and plot the reported share benchmarks."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, root_mean_squared_error
from threadpoolctl import threadpool_limits

from src.acoustic_regression import make_ridge_model
from src.acoustic_validation import (
    EVALUATION_SEED, load_development_references, load_frozen, mix_recorded_windows,
    sample_development_backgrounds,
)
from src.prepare_recorded_submission import _evidence_model

TIMING_WIDTHS = (1, 3, 5, 9)
# First public submission as shown in the participant's leaderboard record.
PUBLIC_RMSE = 0.266255136
PUBLIC_SCORE = 0.733744863
PUBLIC_EVIDENCE_AUC = 0.536355555


def spread_addition(background, rows, profiles, width, linear_energy):
    """Spread the same clip spectrum while keeping the known observed-cell share."""
    observed = np.isfinite(background)
    background_energy = linear_energy(background, observed)
    taper = np.minimum(np.arange(width) + 1, width - np.arange(width))
    added = np.zeros_like(background_energy)
    for index, row in enumerate(rows.itertuples(index=False)):
        original = profiles[row.reference_id]
        if original.shape[0] != 1:
            raise ValueError("The paired timing experiment requires one-slot reference spectra.")
        start = np.clip(row.start_minute_of_addition - width // 2, 0, background.shape[1] - width)
        placed = slice(start, start + width)
        added[index, placed] = taper[:, None] * original * observed[index, placed]

    target = rows["true_share"].to_numpy()
    scale = target / (1 - target) * background_energy.sum(axis=(1, 2)) / added.sum(axis=(1, 2))
    added *= scale[:, None, None]
    mixture = background_energy + added
    np.testing.assert_allclose(added.sum(axis=(1, 2)) / mixture.sum(axis=(1, 2)), target, atol=1e-13, rtol=0)
    levels = np.full_like(mixture, np.nan)
    np.log10(mixture, out=levels, where=observed)
    return 10 * levels


def timing_study(project_root, frozen, expected):
    rng = np.random.default_rng(EVALUATION_SEED)
    bands = frozen.settings["preprocessing"]["band_columns"]
    profiles, references, _ = load_development_references(project_root, len(bands))
    backgrounds, rows = sample_development_backgrounds(project_root, frozen, rng, references["fold"].nunique())
    original, rows = mix_recorded_windows(frozen, backgrounds, rows, profiles, references, rng)
    recorded = pd.read_csv(project_root / "outputs/validation/recorded_predictions.csv", keep_default_na=False)
    identity = ["window_id", "fold", "reference_id", "start_minute_of_addition"]
    pd.testing.assert_frame_equal(rows[identity], recorded[identity])
    target = rows["true_share"].to_numpy()
    np.testing.assert_allclose(target, recorded["true_share"], atol=1e-14, rtol=0)

    features = frozen.inference["_window_features"]
    linear_energy = frozen.inference["linear_band_energy"]
    variants = {1: features(original)}
    for width in TIMING_WIDTHS[1:]:
        variants[width] = features(spread_addition(backgrounds, rows, profiles, width, linear_energy))
    shares = np.empty((len(TIMING_WIDTHS), len(rows)))
    evidence = np.empty_like(shares)
    present = target > 0
    with threadpool_limits(limits=2):
        for fold in sorted(rows["fold"].unique()):
            held = rows["fold"].eq(fold).to_numpy()
            model = make_ridge_model().fit(variants[1].loc[~held], target[~held])
            classifier = _evidence_model().fit(variants[1].loc[~held], present[~held])
            for index, width in enumerate(TIMING_WIDTHS):
                features_held = variants[width].loc[held]
                shares[index, held] = np.clip(model.predict(features_held), 0, 1)
                evidence[index, held] = classifier.predict_proba(features_held)[:, 1]
    timing = pd.DataFrame({
        "minute_slots": TIMING_WIDTHS,
        "windows": len(rows),
        "share_rmse": [root_mean_squared_error(target, estimate) for estimate in shares],
        "evidence_auc": [roc_auc_score(present, estimate) for estimate in evidence],
    })
    np.testing.assert_allclose(timing.at[0, "share_rmse"], expected, atol=1e-13, rtol=0)
    return timing


def plot_benchmark(scores, timing, destination):
    fig, (transfer, spread) = plt.subplots(
        1, 2, figsize=(9, 3.45), gridspec_kw={"width_ratios": [1.38, 1]}, layout="constrained",
    )
    roles = [
        ("Analytic training mean", "#627180", "D", -0.21),
        ("Analytic NMF", "#ba4e14", "^", -0.07),
        ("Analytic Ridge", "#7453a0", "s", 0.07),
        ("Recorded Ridge", "#0074a8", "o", 0.21),
    ]
    positions = np.arange(len(scores))
    for model, color, marker, offset in roles:
        transfer.scatter(scores[model], positions + offset, label=model, color=color, marker=marker, s=30)
    transfer.set(
        xlim=(0.115, 0.37), xlabel="Share RMSE", yticks=positions,
        yticklabels=[label.replace(" / ", "\n") for label in scores.index],
    )
    transfer.invert_yaxis()
    transfer.tick_params(axis="y", length=0)
    transfer.set_title("Transfer across evaluation sets", loc="left", fontweight="bold")
    transfer.legend(loc="lower center", bbox_to_anchor=(0.47, -0.37), ncols=2, frameon=False, fontsize=8)
    transfer.grid(axis="x", alpha=0.20)
    x, y = timing["minute_slots"], timing["share_rmse"]
    spread.plot(x, y, marker="o", color="#0074a8", lw=1.5, ms=4.5)
    for minute, score in zip(x, y, strict=True):
        spread.annotate(
            f"{score:.3f}", (minute, score), xytext=(0, 8), textcoords="offset points",
            ha="center", fontsize=8, bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.8},
        )
    spread.set(
        ylim=(0.14, 0.195), xlim=(0.5, 9.6), xticks=x, xlabel="Nominal minute slots",
        ylabel="Grouped share RMSE",
    )
    spread.set_title("Same share, wider addition", loc="left", fontweight="bold")
    spread.grid(axis="y", alpha=0.20)
    for axis in (transfer, spread):
        axis.spines[["top", "right"]].set_visible(False)
        axis.set_axisbelow(True)
    fig.savefig(destination, dpi=225, facecolor="white")
    plt.close(fig)


def analyze(project_root):
    validation = project_root / "outputs/validation"
    frozen = load_frozen(project_root)
    bird = frozen.settings["metrics"]
    baseline = np.full(len(frozen.development), frozen.training["true_share"].mean())
    development = pd.read_csv(validation / "recorded_scores.csv", index_col="model")["RMSE"]
    refinement = pd.read_csv(validation / "refinement_scores.csv", index_col="model")
    holdout = pd.read_csv(validation / "final_holdout/scores.csv", index_col="model")["RMSE"]
    recorded_oof = refinement.at["Recorded Ridge", "pooled_rmse"]
    scores = pd.DataFrame([
        [
            root_mean_squared_error(frozen.development["true_share"], baseline),
            bird["NMF"]["RMSE"], bird["Ridge"]["RMSE"], np.nan,
        ],
        [development["Training mean"], development["NMF"], development["Ridge"], recorded_oof],
        [holdout["Training mean"], holdout["NMF"], holdout["Ridge"], holdout["Selected"]],
        [np.nan, np.nan, np.nan, PUBLIC_RMSE],
    ], index=["Bird Island / analytic", "Recorded / development", "Saldanha Bay / holdout", "Public / challenge"],
        columns=["Analytic training mean", "Analytic NMF", "Analytic Ridge", "Recorded Ridge"],
    )
    timing = timing_study(project_root, frozen, recorded_oof)
    outputs = project_root / "outputs/writeup"
    figures = project_root / "writeup/figures"
    outputs.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    plot_benchmark(scores, timing, figures / "benchmark_transfer.png")
    scores.to_csv(outputs / "share_rmse.csv", index_label="evaluation")
    timing.to_csv(outputs / "timing_scores.csv", index=False, float_format="%.10g")
    public = {
        "source": "Participant record of first public challenge submission",
        "score": PUBLIC_SCORE, "share_rmse": PUBLIC_RMSE, "evidence_auc": PUBLIC_EVIDENCE_AUC,
    }
    (outputs / "public_result.json").write_text(json.dumps(public, indent=2) + "\n", encoding="utf-8")
    print(scores.to_string())
    print(timing.to_string(index=False))


if __name__ == "__main__":
    analyze(Path(__file__).resolve().parents[1])
