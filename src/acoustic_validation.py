"""Audit and evaluate fixed NMF and Ridge models on controlled mixtures."""

from dataclasses import dataclass
from pathlib import Path
import runpy

import joblib
import numpy as np
import pandas as pd
from scipy.io import wavfile
from scipy.signal import periodogram
from threadpoolctl import threadpool_limits

from src.acoustic_regression import _sample_background_windows, validation_scores
from src.fetch_hearmyship import DEVELOPMENT_DAYS, FINAL_DAYS
from src.freeze_nmf import BUNDLE_NAME, sha256, verify_bundle

ACOUSTICS = Path("data/raw/South_African_Real_Acoustics/acoustics")
DEVELOPMENT_BACKGROUNDS = {
    "New Durban periods": "02_Durban.parquet",
    "Fish Hoek recorders": "09_Fish_Hoek.parquet",
    "Riy Banks recordings": "06_Riy_Banks.parquet",
}
FINAL_BACKGROUND = "13_Saldhana_Bay.parquet"
EVALUATION_SEED = 20261128
PERIOD_HOURS = 2
MAX_GROUPS_PER_SITE = 24
WINDOWS_PER_GROUP = 6
SHARE_LEVELS = (0.0, 0.08, 0.18, 0.35, 0.55, 0.70)


@dataclass(frozen=True)
class FrozenBenchmark:
    directory: Path
    settings: dict
    training: pd.DataFrame
    development: pd.DataFrame
    background_basis: np.ndarray
    addition_basis: np.ndarray
    ridge: object
    inference: dict

    def predict(self, windows_db):
        """Score mixed windows with the archived code and fitted parameters."""
        nmf = self.inference["estimate_added_share"](
            windows_db, self.background_basis, self.addition_basis
        )
        features = self.inference["_window_features"](windows_db)
        with threadpool_limits(limits=2):
            ridge = self.ridge.predict(features)
        return {
            "NMF": np.clip(nmf, 0, 1),
            "Ridge": np.clip(ridge, 0, 1),
            "Training mean": np.full(len(windows_db), self.training["true_share"].mean()),
        }


def load_frozen(project_root):
    directory = Path(project_root) / "models" / BUNDLE_NAME
    settings = verify_bundle(directory)
    with np.load(directory / "bases.npz") as bases:
        background_basis = bases["background_basis"]
        addition_basis = bases["addition_basis"]
    csv_options = dict(parse_dates=["window_start"], keep_default_na=False, float_precision="round_trip")
    return FrozenBenchmark(
        directory,
        settings,
        pd.read_csv(directory / "training_windows.csv", **csv_options),
        pd.read_csv(directory / "development_predictions.csv", **csv_options),
        background_basis,
        addition_basis,
        joblib.load(directory / "ridge.joblib"),
        runpy.run_path(str(directory / "inference.py")),
    )


def audit_frozen(project_root, frozen):
    """Check source groups, mask-aware targets, preprocessing and replay."""
    training, development = frozen.training, frozen.development
    for split in (training, development):
        assert split["window_id"].is_unique
        ordered = split.sort_values(["site", "recorder", "window_start"])
        steps = ordered.groupby(["site", "recorder"])["window_start"].diff().dropna()
        assert steps.ge(pd.Timedelta(minutes=15)).all()
        target = split["added_energy"] / (split["background_energy"] + split["added_energy"])
        np.testing.assert_allclose(split["true_share"], target, rtol=0, atol=1e-14)
    assert set(training["site"]).isdisjoint(development["site"])
    assert set(training["recorder"]).isdisjoint(development["recorder"])
    training_refs = set(training.loc[training["true_share"].gt(0), "reference_id"])
    development_refs = set(development.loc[development["true_share"].gt(0), "reference_id"])
    assert training_refs and development_refs and training_refs.isdisjoint(development_refs)
    origins = {}
    for relative, digest in frozen.settings["source_sha256"].items():
        path = Path(project_root) / relative
        assert sha256(path) == digest
        records = pd.read_parquet(path, columns=["site", "recorder", "src_file"]).drop_duplicates()
        for site, group in records.groupby("site"):
            origins[site] = set(zip(group["recorder"], group["src_file"], strict=True))
    train_origins = set().union(*(origins[site] for site in training["site"].unique()))
    development_origins = set().union(*(origins[site] for site in development["site"].unique()))
    assert train_origins.isdisjoint(development_origins)

    with np.load(frozen.directory / "mixed_windows.npz") as windows:
        for key, table in (("train", training), ("development", development)):
            values, mask = windows[f"{key}_db"], windows[f"{key}_observed"]
            np.testing.assert_array_equal(np.isfinite(values), mask)
            np.testing.assert_array_equal(mask.sum(axis=(1, 2)), table["observed_cells"])
            totals = frozen.inference["linear_band_energy"](values, mask).sum(axis=(1, 2))
            np.testing.assert_allclose(totals, table["background_energy"] + table["added_energy"], rtol=1e-12)

        train_features = frozen.inference["_window_features"](windows["train_db"])
        medians = train_features.median().fillna(0)
        imputed = train_features.fillna(medians).to_numpy()
        np.testing.assert_allclose(frozen.ridge.named_steps["simpleimputer"].statistics_, medians)
        np.testing.assert_allclose(frozen.ridge.named_steps["standardscaler"].mean_, imputed.mean(axis=0))
        np.testing.assert_allclose(frozen.ridge.named_steps["standardscaler"].var_, imputed.var(axis=0))
        replayed = frozen.predict(windows["development_db"])
    for model, column in (("NMF", "nmf_prediction"), ("Ridge", "ridge_prediction")):
        np.testing.assert_allclose(replayed[model], development[column], rtol=0, atol=1e-12)

    # A partial-band fixture verifies reconstructed energy weighting in the archived predictor.
    background_basis = np.array([[0.6, 0.3, 0.1]])
    added_basis = np.array([[0.1, 0.3, 0.6]])
    energy = 5 * background_basis + 2 * added_basis
    energy[0, 2] = np.nan
    share = frozen.inference["estimate_added_share"](
        (10 * np.log10(energy))[None, :, :], background_basis, added_basis
    )
    np.testing.assert_allclose(share, [2 * 0.4 / (5 * 0.9 + 2 * 0.4)])
    return pd.DataFrame([
        ("Source provenance", f"{len(train_origins)} train and {len(development_origins)} development export files, disjoint"),
        ("Added energy labels", "Energy totals match saved mixed windows on the observed mask"),
        ("Analytic references", f"{len(training_refs)} training draws and {len(development_refs)} separate development draws"),
        ("Ridge preprocessing", "Fitted medians and scaler moments match training features"),
        ("NMF inference", "Frozen bases, mixed levels and their observed cells; partial-band fixture replayed"),
        ("Bird Island replay", f"NMF RMSE {frozen.settings['metrics']['NMF']['RMSE']:.10f}"),
    ], columns=["check", "evidence"])


def _background_choice(candidates, rng, blocked_periods, fold_count):
    block_start = candidates["window_start"].dt.floor(f"{PERIOD_HOURS}h")
    keys = pd.MultiIndex.from_arrays([candidates["recorder"], block_start])
    choices = candidates.loc[~keys.isin(blocked_periods)].copy()
    choices["background_group"] = (
        choices["site"] + "|" + choices["recorder"] + "|"
        + block_start.loc[choices.index].dt.strftime("%Y-%m-%dT%H:%M")
    )
    group_ids = choices["background_group"].drop_duplicates()
    group_ids = group_ids.sample(n=min(MAX_GROUPS_PER_SITE, len(group_ids)), random_state=rng)
    if len(group_ids) < fold_count:
        raise ValueError("Too few independent background periods for the declared folds.")
    fold_by_group = pd.Series(np.arange(len(group_ids)) % fold_count, index=group_ids)
    sample = (
        choices.loc[choices["background_group"].isin(group_ids)]
        .sample(frac=1, random_state=rng)
        .groupby("background_group", sort=False)
        .head(WINDOWS_PER_GROUP)
        .copy()
    )
    sample["fold"] = sample["background_group"].map(fold_by_group)
    return sample


def sample_development_backgrounds(project_root, frozen, rng, fold_count):
    used = pd.concat([frozen.training, frozen.development], ignore_index=True)
    # Block neighboring minutes too, allowing for brief deviations from minute durations.
    used_periods = set()
    for delta in (-15, 0, 15):
        covered = (used["window_start"] + pd.Timedelta(minutes=delta)).dt.floor(f"{PERIOD_HOURS}h")
        used_periods.update(zip(used["recorder"], covered, strict=True))

    all_windows, all_rows = [], []
    for cohort, filename in DEVELOPMENT_BACKGROUNDS.items():
        windows, rows = _sample_background_windows(
            Path(project_root) / ACOUSTICS / filename,
            rng,
            select_windows=lambda eligible: _background_choice(eligible, rng, used_periods, fold_count),
        )
        all_windows.append(windows)
        all_rows.append(rows.assign(cohort=cohort, background_file=filename))
    manifest = pd.concat(all_rows, ignore_index=True)
    ids = background_window_ids(manifest)
    assert ids.is_unique and set(ids).isdisjoint(used["window_id"])
    manifest.insert(0, "window_id", ids)
    return np.concatenate(all_windows), manifest


def background_window_ids(rows):
    timestamp = rows["window_start"].dt.strftime("%Y-%m-%dT%H:%M:%S")
    return rows["site"] + "|" + rows["recorder"] + "|" + timestamp


def _wav_minute_energy(path, n_bands):
    rate, raw = wavfile.read(path)
    if raw.ndim == 2:
        raw = raw[:, 0]
    samples = raw.astype(float)
    if np.issubdtype(raw.dtype, np.unsignedinteger):
        samples -= (np.iinfo(raw.dtype).max + 1) / 2
    centres = 10.0 ** (1.5 + 0.1 * np.arange(n_bands))
    upper = centres * 10**0.05
    seconds = min(len(samples) // rate, 15 * 60)
    if seconds == 0 or upper.max() > rate / 2:
        raise ValueError(f"{path.name} lacks duration or coverage for the evaluation grid.")
    frequency, density = periodogram(
        samples[:seconds * rate].reshape(seconds, rate),
        fs=rate, window="hann", scaling="density", axis=1,
    )
    scale = frequency[1] - frequency[0]
    power = np.column_stack([
        density[:, (frequency >= lower) & (frequency < high)].sum(axis=1) * scale
        for lower, high in zip(centres / 10**0.05, upper, strict=True)
    ])
    levels = np.zeros(((seconds + 59) // 60, n_bands))
    # One measured second contributes one sixtieth of its band power to the minute mean.
    np.add.at(levels, np.arange(seconds) // 60, power / 60)
    total = levels.sum()
    if not np.isfinite(total) or total <= 0:
        raise ValueError(f"{path.name} has no finite energy in the required bands.")
    return levels / total, rate, seconds


def load_development_references(project_root, n_bands):
    directory = Path(project_root) / "data/external/hearmyship"
    index = pd.read_csv(directory / "recordings.csv", keep_default_na=False)
    development = index.loc[index["split"].eq("development")].copy().reset_index(drop=True)
    reserved = index.loc[index["split"].eq("final_holdout")]
    assert index["reference_id"].is_unique
    assert development["sha256"].is_unique
    assert set(development["recording_group"]) == set(DEVELOPMENT_DAYS)
    assert set(reserved["recording_group"]) == set(FINAL_DAYS)
    assert set(development["recording_group"]).isdisjoint(reserved["recording_group"])
    profiles, development = load_reference_waveforms(directory, development, n_bands)
    return profiles, development, reserved


def load_reference_waveforms(directory, references, n_bands):
    references = references.copy()
    profiles, rates, durations = {}, [], []
    for clip in references.itertuples(index=False):
        path = directory / clip.filename
        assert sha256(path) == clip.sha256
        profile, rate, seconds = _wav_minute_energy(path, n_bands)
        profiles[clip.reference_id] = profile
        rates.append(rate)
        durations.append(seconds)
    references["sample_rate_hz"] = rates
    references["used_seconds"] = durations
    return profiles, references


def make_recorded_evaluation(project_root, frozen):
    rng = np.random.default_rng(EVALUATION_SEED)
    profiles, references, reserved = load_development_references(
        project_root, len(frozen.settings["preprocessing"]["band_columns"])
    )
    windows, rows = sample_development_backgrounds(project_root, frozen, rng, len(DEVELOPMENT_DAYS))
    mixed, rows = mix_recorded_windows(frozen, windows, rows, profiles, references, rng)
    return mixed, rows, references, reserved


def mix_recorded_windows(frozen, windows, rows, profiles, references, rng):
    eligible_clips = references.groupby("fold")["reference_id"].agg(list).to_dict()
    reference_ids = [rng.choice(eligible_clips[fold]) for fold in rows["fold"]]
    reference_metadata = references.set_index("reference_id")
    desired = np.resize(SHARE_LEVELS, len(windows))
    rng.shuffle(desired)
    mask = np.isfinite(windows)
    background = frozen.inference["linear_band_energy"](windows, mask)
    background_total = background.sum(axis=(1, 2))
    addition = np.zeros_like(background)
    offsets = []
    for index, reference_id in enumerate(reference_ids):
        profile = profiles[reference_id]
        possible = [
            offset
            for offset in range(windows.shape[1] - len(profile) + 1)
            if (profile * mask[index, offset:offset + len(profile)]).sum() > 0
        ]
        offset = int(rng.choice(possible))
        addition[index, offset:offset + len(profile)] = profile * mask[index, offset:offset + len(profile)]
        offsets.append(offset)
    scale = desired / (1 - desired) * background_total / addition.sum(axis=(1, 2))
    addition *= scale[:, None, None]
    mixture_energy = background + addition
    mixed = np.full_like(mixture_energy, np.nan)
    np.log10(mixture_energy, out=mixed, where=mask)
    target = addition.sum(axis=(1, 2)) / mixture_energy.sum(axis=(1, 2))
    np.testing.assert_allclose(target, desired, rtol=0, atol=1e-13)
    rows = rows.assign(
        reference_id=reference_ids,
        recording_group=reference_metadata.loc[reference_ids, "recording_group"].to_numpy(),
        start_minute_of_addition=offsets,
        addition_scale=scale,
        added_energy=addition.sum(axis=(1, 2)),
        background_energy=background_total,
        true_share=target,
        coverage=np.where(mask.all(axis=(1, 2)), "Complete", "With gaps"),
        strength=np.select([target == 0, target < 0.25], ["Zero", "Weak"], default="Strong"),
    )
    assert rows.groupby("background_group")["fold"].nunique().max() == 1
    assert rows.groupby("recording_group")["fold"].nunique().max() == 1
    return mixed * 10, rows


def prediction_table(rows, predictions):
    results = rows.copy()
    for name, values in predictions.items():
        results[name] = values
    return results


def error_slices(results, models, dimensions):
    summaries = []
    for dimension in dimensions:
        for group, subset in results.groupby(dimension, sort=False):
            scores = validation_scores(subset["true_share"], {name: subset[name] for name in models})
            scores["bias"] = [float((subset[name] - subset["true_share"]).mean()) for name in models]
            scores["windows"] = len(subset)
            scores["background_periods"] = subset["background_group"].nunique()
            scores["passage_recordings"] = subset.loc[subset["true_share"].gt(0), "reference_id"].nunique()
            summaries.append(scores.assign(dimension=dimension, group=group).reset_index())
    return pd.concat(summaries, ignore_index=True)
