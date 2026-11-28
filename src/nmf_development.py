"""Compare a small set of NMF refinements on grouped development folds."""

import json
from pathlib import Path
import runpy

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import NMF
from sklearn.metrics import root_mean_squared_error
from threadpoolctl import threadpool_limits

from src.acoustic_regression import make_ridge_model
from src.acoustic_validation import ACOUSTICS
from src.freeze_nmf import sha256, staged_artifacts

SELECTED_NAME = "nmf_recorded_selected_v1"
COMPONENT_COUNTS = ((4, 3), (8, 5))
BLEND_WEIGHTS = (0.25, 0.5, 0.75)


def _training_spectra(project_root, frozen):
    original = runpy.run_path(str(frozen.directory / "acoustic_regression.py"))
    seed = np.random.SeedSequence(frozen.settings["seed"]).spawn(2)[0]
    training = original["_build_partition"](
        project_root / ACOUSTICS, original["TRAIN_SITES"], seed, keep_sources=True
    )
    with np.load(frozen.directory / "mixed_windows.npz") as saved:
        np.testing.assert_array_equal(training.windows_db, saved["train_db"])
    with np.load(frozen.directory / "bases.npz") as saved:
        window, minute = saved["training_background_frames"].T
    complete = np.isfinite(training.windows_db).all(axis=2)
    background = training.source_energies.background[window, minute]
    addition = np.where(complete[:, :, None], training.source_energies.addition, 0).sum(axis=1)
    return background, addition


def _fit_basis(energy, components, settings):
    total = energy.sum(axis=1)
    positive = total > 0
    fit = NMF(
        n_components=components,
        init=settings["init"],
        solver=settings["solver"],
        beta_loss=settings["beta_loss"],
        tol=settings["tol"],
        max_iter=2000,
        random_state=settings["random_state"],
    ).fit(energy[positive] / total[positive, None])
    return fit.components_ / fit.components_.sum(axis=1, keepdims=True), int(fit.n_iter_)


def _feature_matrix(frozen, windows_db, nmf_share=None):
    features = frozen.inference["_window_features"](windows_db)
    if nmf_share is not None:
        features = features.assign(nmf_share=nmf_share)
    return features


def _grouped_ridge_predictions(features, rows):
    predictions = np.empty(len(features))
    for fold in sorted(rows["fold"].unique()):
        held = rows["fold"].eq(fold).to_numpy()
        for column in ("background_group", "recording_group"):
            assert set(rows.loc[held, column]).isdisjoint(rows.loc[~held, column])
        model = make_ridge_model().fit(features.loc[~held], rows.loc[~held, "true_share"])
        predictions[held] = model.predict(features.loc[held])
    return np.clip(predictions, 0, 1)


def choose_on_development(project_root, frozen, windows_db, rows, base_predictions):
    """Freeze the lowest mean fold RMSE among the specified model candidates."""
    output_dir = project_root / "outputs/validation"
    output_dir.mkdir(parents=True, exist_ok=True)
    trials = dict(base_predictions)
    configs = {
        "NMF": {"kind": "frozen_nmf"},
        "Ridge": {"kind": "frozen_ridge"},
    }
    background, addition = _training_spectra(project_root, frozen)
    fitted_bases = {}
    with threadpool_limits(limits=2):
        for counts in COMPONENT_COUNTS:
            count_bg, count_add = counts
            name = f"NMF ({count_bg}, {count_add})"
            bg_basis, bg_iter = _fit_basis(background, count_bg, frozen.settings["nmf"])
            add_basis, add_iter = _fit_basis(addition, count_add, frozen.settings["nmf"])
            fitted_bases[name] = (bg_basis, add_basis)
            trials[name] = np.clip(
                frozen.inference["estimate_added_share"](windows_db, bg_basis, add_basis), 0, 1
            )
            configs[name] = {
                "kind": "new_bases", "components": list(counts),
                "max_iter": 2000, "iterations": [bg_iter, add_iter],
            }

        plain = _feature_matrix(frozen, windows_db)
        augmented = plain.assign(nmf_share=base_predictions["NMF"])
        ridge_features = {"Recorded Ridge": plain, "Recorded Ridge + NMF": augmented}
        for name, features in ridge_features.items():
            trials[name] = _grouped_ridge_predictions(features, rows)
            configs[name] = {"kind": "recorded_ridge", "uses_nmf_share": name == "Recorded Ridge + NMF"}

    for weight in BLEND_WEIGHTS:
        name = f"{weight:.0%} NMF + {1 - weight:.0%} Ridge"
        trials[name] = weight * trials["NMF"] + (1 - weight) * trials["Ridge"]
        configs[name] = {"kind": "blend", "nmf_weight": weight}

    targets = rows["true_share"].to_numpy()
    folds = rows["fold"].to_numpy()
    fold_rows = []
    for name, prediction in trials.items():
        for fold in sorted(np.unique(folds)):
            held = folds == fold
            fold_rows.append({
                "model": name, "fold": int(fold), "windows": int(held.sum()),
                "RMSE": root_mean_squared_error(targets[held], prediction[held]),
            })
    fold_scores = pd.DataFrame(fold_rows)
    scores = fold_scores.groupby("model")["RMSE"].agg(mean_fold_rmse="mean", worst_fold_rmse="max")
    scores["pooled_rmse"] = pd.Series({
        name: root_mean_squared_error(targets, prediction) for name, prediction in trials.items()
    })
    scores = scores.sort_values("mean_fold_rmse", kind="stable")
    winner = next(name for name in scores.index if name in configs)
    fold_scores.to_csv(output_dir / "refinement_fold_scores.csv", index=False)
    scores.to_csv(output_dir / "refinement_scores.csv")
    rows[["window_id", "background_group", "recording_group", "fold", "true_share"]].assign(
        **trials
    ).to_csv(output_dir / "refinement_predictions.csv", index=False)

    destination = project_root / "models" / SELECTED_NAME
    settings = {
        "name": winner,
        "configuration": configs[winner],
        "selection_metric": "Mean RMSE across four disjoint recording-date and background-block folds",
        "score": float(scores.loc[winner, "mean_fold_rmse"]),
        "base_run_sha256": sha256(frozen.directory / "run.json"),
        "development_predictions_sha256": sha256(output_dir / "recorded_predictions.csv"),
    }
    if destination.exists():
        previous = read_selection(destination, frozen)
        for key in settings:
            if settings[key] != previous[key]:
                raise ValueError("Development results changed after freezing the selection.")
        return scores, previous

    with staged_artifacts(destination) as staging:
        if winner in fitted_bases:
            bg, add = fitted_bases[winner]
            np.savez(staging / "bases.npz", background_basis=bg, addition_basis=add)
        if winner in ridge_features:
            with threadpool_limits(limits=2):
                fitted = make_ridge_model().fit(ridge_features[winner], targets)
            joblib.dump(fitted, staging / "ridge.joblib")
        settings["artifacts"] = {path.name: sha256(path) for path in staging.iterdir()}
        (staging / "selection.json").write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    return scores, settings


def read_selection(directory, frozen):
    settings = json.loads((directory / "selection.json").read_text(encoding="utf-8"))
    if settings["base_run_sha256"] != sha256(frozen.directory / "run.json"):
        raise ValueError("The selected model points to a different Bird Island run.")
    for filename, digest in settings["artifacts"].items():
        if sha256(directory / filename) != digest:
            raise ValueError(f"Selected-model artifact changed: {filename}")
    return settings


def predict_selected(directory, settings, frozen, windows_db, base_predictions):
    configuration = settings["configuration"]
    kind = configuration["kind"]
    if kind == "frozen_nmf":
        return base_predictions["NMF"]
    if kind == "frozen_ridge":
        return base_predictions["Ridge"]
    if kind == "blend":
        weight = configuration["nmf_weight"]
        return weight * base_predictions["NMF"] + (1 - weight) * base_predictions["Ridge"]
    if kind == "new_bases":
        with np.load(directory / "bases.npz") as bases:
            return np.clip(frozen.inference["estimate_added_share"](
                windows_db, bases["background_basis"], bases["addition_basis"]
            ), 0, 1)
    if kind == "recorded_ridge":
        nmf_share = base_predictions["NMF"] if configuration["uses_nmf_share"] else None
        features = _feature_matrix(frozen, windows_db, nmf_share)
        with threadpool_limits(limits=2):
            return np.clip(joblib.load(directory / "ridge.joblib").predict(features), 0, 1)
    raise ValueError(f"Unknown selected model kind: {kind}")
