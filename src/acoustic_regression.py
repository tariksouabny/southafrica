"""Shared data and evaluation for the artificial-addition regression benchmark."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

WINDOW_MINUTES = 15
BAND_COLUMNS = [
    f"TOL_{10 ** (1.5 + band_index / 10):.1f}".removesuffix(".0")
    for band_index in range(25)
]
TRAIN_SITES = ("02_Durban.parquet", "03_Cape_Recife.parquet", "10_Sea_Point.parquet")
VALIDATION_SITES = ("04_Bird_Island.parquet",)
DEMO_SEED = 42
MAX_WINDOWS_PER_SITE = 500
MIN_DURATION_SECONDS = 55
MIN_OBSERVED_FRACTION = 0.8
RIDGE_ALPHA = 10.0


@dataclass(frozen=True)
class SourceEnergies:
    background: np.ndarray
    addition: np.ndarray


@dataclass(frozen=True)
class RegressionPartition:
    features: pd.DataFrame
    target: np.ndarray
    background_windows: pd.DataFrame
    windows_db: np.ndarray
    source_energies: SourceEnergies | None = None


def _sample_background_windows(
    site_file, rng, *, select_windows=None, minimum_observed_fraction=MIN_OBSERVED_FRACTION
):
    """Place eligible rows into non-overlapping windows on the export clock."""
    observations = pd.read_parquet(
        site_file, columns=["site", "recorder", "t", "dur", *BAND_COLUMNS]
    )
    observations["minute"] = observations["t"].dt.floor("min")
    collisions = observations.duplicated(["recorder", "minute"], keep=False)
    eligible = (
        observations["minute"].notna()
        & observations["recorder"].notna()
        & observations["dur"].ge(MIN_DURATION_SECONDS)
        & ~collisions
    )
    rows = observations.loc[eligible].copy()
    rows["window_start"] = rows["minute"].dt.floor(f"{WINDOW_MINUTES}min")
    rows["observed_cells"] = np.isfinite(rows[BAND_COLUMNS]).sum(axis=1)

    window_keys = ["site", "recorder", "window_start"]
    coverage = rows.groupby(window_keys)["observed_cells"].sum().reset_index()
    minimum_cells = minimum_observed_fraction * WINDOW_MINUTES * len(BAND_COLUMNS)
    candidates = coverage.loc[coverage["observed_cells"].ge(minimum_cells)]
    if candidates.empty:
        raise ValueError(f"No eligible background windows in {site_file.name}.")

    windows = (
        candidates.sample(n=min(len(candidates), MAX_WINDOWS_PER_SITE), random_state=rng)
        if select_windows is None
        else select_windows(candidates)
    ).reset_index(drop=True)
    selected = rows.merge(
        windows[window_keys].assign(window_index=windows.index),
        on=window_keys,
        validate="many_to_one",
    )
    minute_index = (selected["minute"] - selected["window_start"]).dt.total_seconds() // 60
    levels = np.full((len(windows), WINDOW_MINUTES, len(BAND_COLUMNS)), np.nan, dtype=np.float32)
    levels[selected["window_index"].to_numpy(), minute_index.to_numpy(dtype=int)] = (
        selected[BAND_COLUMNS].to_numpy(dtype=np.float32)
    )
    levels[~np.isfinite(levels)] = np.nan
    return levels, windows


def linear_band_energy(levels_db, observed):
    """Convert observed dB cells to relative linear energy for summation."""
    return np.where(observed, 10.0 ** (levels_db.astype(float) / 10), 0.0)


def _mix_artificial_additions(background_db, rng):
    """Make artificial additions and compute their shares over observed cells."""
    observed = np.isfinite(background_db)
    background_energy = linear_band_energy(background_db, observed)

    # Smooth time and frequency profiles provide independent artificial references.
    minutes = np.arange(WINDOW_MINUTES)[None, :, None]
    bands = np.linspace(0, 1, len(BAND_COLUMNS))[None, None, :]
    draw_shape = (len(background_db), 1, 1)
    time_center = rng.uniform(3, 12, size=draw_shape)
    time_width = rng.uniform(1.5, 3.5, size=draw_shape)
    band_center = rng.uniform(0.05, 0.55, size=draw_shape)
    band_width = rng.uniform(0.10, 0.30, size=draw_shape)
    reference = np.exp(-0.5 * ((minutes - time_center) / time_width) ** 2)
    reference = reference * np.exp(-0.5 * ((bands - band_center) / band_width) ** 2)
    reference = np.where(observed, reference, 0.0)

    desired_share = rng.uniform(0.02, 0.75, size=len(background_db))
    desired_share[rng.random(len(background_db)) < 0.25] = 0.0
    background_total = background_energy.sum(axis=(1, 2))
    reference_total = reference.sum(axis=(1, 2))
    scale = (desired_share / (1 - desired_share)) * background_total / reference_total
    added_energy = reference * scale[:, None, None]
    mixed_energy = background_energy + added_energy
    target = added_energy.sum(axis=(1, 2)) / mixed_energy.sum(axis=(1, 2))

    mixed_db = np.full_like(mixed_energy, np.nan)
    np.log10(mixed_energy, out=mixed_db, where=observed)
    return mixed_db * 10, target, scale, SourceEnergies(background_energy, added_energy)


def _window_features(windows_db):
    """Summarize each mixture using the band levels and coverage it contains."""
    levels = np.ma.masked_invalid(windows_db)
    medians = np.ma.median(levels, axis=1).filled(np.nan)
    ranges = (levels.max(axis=1) - levels.min(axis=1)).filled(np.nan)
    mean_step = np.ma.abs(np.ma.diff(levels, axis=1)).mean(axis=(1, 2)).filled(np.nan)
    observed_fraction = np.isfinite(windows_db).mean(axis=(1, 2))

    names = [f"{band}_median_db" for band in BAND_COLUMNS]
    names += [f"{band}_range_db" for band in BAND_COLUMNS]
    names += ["mean_abs_minute_change_db", "observed_fraction"]
    return pd.DataFrame(
        np.column_stack([medians, ranges, mean_step, observed_fraction]), columns=names
    )


def _build_partition(acoustics_dir, site_names, seed, *, keep_sources=False):
    sampling_seed, addition_seed = seed.spawn(2)
    sampling_rng = np.random.default_rng(sampling_seed)
    sampled = [_sample_background_windows(acoustics_dir / name, sampling_rng) for name in site_names]
    levels, manifests = zip(*sampled, strict=True)
    background = np.concatenate(levels)
    mixture, target, scale, source_energies = _mix_artificial_additions(
        background, np.random.default_rng(addition_seed)
    )
    manifest = pd.concat(manifests, ignore_index=True).assign(addition_scale=scale)
    return RegressionPartition(
        features=_window_features(mixture),
        target=target,
        background_windows=manifest,
        windows_db=mixture,
        source_energies=source_energies if keep_sources else None,
    )


def build_demo_partitions(project_root, *, include_training_sources=False):
    """Split by site and optionally retain the known training mixture components."""
    acoustics_dir = Path(project_root) / "data/raw/South_African_Real_Acoustics/acoustics"
    train_seed, validation_seed = np.random.SeedSequence(DEMO_SEED).spawn(2)
    train = _build_partition(
        acoustics_dir, TRAIN_SITES, train_seed, keep_sources=include_training_sources
    )
    validation = _build_partition(acoustics_dir, VALIDATION_SITES, validation_seed)
    return train, validation


def make_ridge_model():
    return make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        StandardScaler(),
        Ridge(alpha=RIDGE_ALPHA),
    )


def make_boosting_model():
    return HistGradientBoostingRegressor(
        loss="squared_error",
        learning_rate=0.08,
        max_iter=100,
        max_leaf_nodes=15,
        min_samples_leaf=20,
        l2_regularization=1.0,
        early_stopping=False,
        random_state=DEMO_SEED,
    )


def validation_scores(target, predictions):
    """Score each model after applying the share's allowed prediction range."""
    rows = {}
    for model, predicted_share in predictions.items():
        bounded = np.clip(predicted_share, 0, 1)
        rmse = root_mean_squared_error(target, bounded)
        rows[model] = {
            "RMSE": rmse,
            "MAE": mean_absolute_error(target, bounded),
            "1 - RMSE": 1 - rmse,
        }
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("model")
