"""Prepare and dry-run a candidate package using recorded development data."""

from importlib.metadata import version
import inspect
import json
from pathlib import Path
import platform
from tempfile import TemporaryDirectory
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from src.acoustic_validation import load_frozen, make_recorded_evaluation
from src.freeze_nmf import sha256, staged_artifacts, verify_bundle
from src.nmf_development import SELECTED_NAME, read_selection
from src.recorded_submission import OUTPUT_COLUMNS, SUBMISSION_BUNDLE, load_submission, write_submission


def _evidence_model():
    return make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        StandardScaler(),
        LogisticRegression(C=1.0, max_iter=1000),
    )


def prepare(project_root):
    frozen = load_frozen(project_root)
    selection_dir = project_root / "models" / SELECTED_NAME
    selected = read_selection(selection_dir, frozen)
    if selected["configuration"] != {"kind": "recorded_ridge", "uses_nmf_share": False}:
        raise ValueError("This package expects the selected Recorded Ridge model.")
    validation_dir = project_root / "outputs/validation"
    rows_path = validation_dir / "recorded_predictions.csv"
    if sha256(rows_path) != selected["development_predictions_sha256"]:
        raise ValueError("The recorded development data changed after selection.")

    windows, rows, recordings, _ = make_recorded_evaluation(project_root, frozen)
    archived_rows = pd.read_csv(rows_path)
    pd.testing.assert_series_equal(rows["window_id"], archived_rows["window_id"])
    for column in ("fold", "reference_id"):
        np.testing.assert_array_equal(rows[column], archived_rows[column])
    np.testing.assert_allclose(rows["true_share"], archived_rows["true_share"], rtol=0, atol=1e-14)

    destination = project_root / "models" / SUBMISSION_BUNDLE
    share = selection_dir / "ridge.joblib"
    if destination.exists():
        packaged = verify_bundle(destination)
        if (
            sha256(destination / "share.joblib") != sha256(share)
            or packaged["share_selection_sha256"] != sha256(selection_dir / "selection.json")
        ):
            raise ValueError("The packaged share model differs from the selected checkpoint.")
        return destination, windows

    features = frozen.inference["_window_features"](windows)
    added = rows["true_share"].gt(0).astype(int)
    evidence_oof = np.empty(len(rows))
    start = perf_counter()
    with threadpool_limits(limits=2):
        for fold in sorted(rows["fold"].unique()):
            held = rows["fold"].eq(fold)
            for column in ("background_group", "recording_group"):
                assert set(rows.loc[held, column]).isdisjoint(rows.loc[~held, column])
            evidence = _evidence_model().fit(features.loc[~held], added[~held])
            evidence_oof[held] = evidence.predict_proba(features.loc[held])[:, 1]
        evidence = _evidence_model().fit(features, added)
    evidence_fit_seconds = perf_counter() - start

    with staged_artifacts(destination) as staging:
        (staging / "share.joblib").write_bytes(share.read_bytes())
        joblib.dump(evidence, staging / "evidence.joblib")
        bands = frozen.settings["preprocessing"]["band_columns"]
        feature_source = inspect.getsource(frozen.inference["_window_features"])
        (staging / "features.py").write_text(
            f"import numpy as np\nimport pandas as pd\n\nBAND_COLUMNS = {bands!r}\n\n"
            + feature_source, encoding="utf-8",
        )
        recordings.to_csv(staging / "training_recordings.csv", index=False)
        rows[["window_id", "background_group", "recording_group", "reference_id", "fold"]].assign(
            true_share=rows["true_share"], controlled_addition=added, oof_evidence=evidence_oof
        ).to_csv(staging / "evidence_development.csv", index=False, float_format="%.17g")
        settings = {
            "share_model": selected["name"],
            "share_selection_sha256": sha256(selection_dir / "selection.json"),
            "share_development_predictions_sha256": sha256(rows_path),
            "evidence": "LogisticRegression(C=1), trained on recorded development controlled additions",
            "evidence_grouped_oof_auc": roc_auc_score(added, evidence_oof),
            "development_windows": len(rows),
            "ordered_features": features.columns.tolist(),
            "window_minutes": frozen.settings["preprocessing"]["window_minutes"],
            "band_columns": bands,
            "empty_window_share": rows["true_share"].mean(),
            "empty_window_evidence": added.mean(),
            "python": platform.python_version(),
            "packages": {
                package: version(package)
                for package in ("numpy", "pandas", "scikit-learn", "joblib", "threadpoolctl")
            },
            "evidence_fit_seconds": evidence_fit_seconds,
            "hardware": {"processor": platform.processor(), "thread_limit": 2},
            "artifacts": {path.name: sha256(path) for path in staging.iterdir()},
        }
        (staging / "run.json").write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")

    return destination, windows


def dry_run(project_root, bundle, windows):
    model = load_submission(bundle)
    # Use every recorded development row plus one all-missing input to test the fixed fallback.
    fixtures = np.concatenate([windows, np.full((1, *windows.shape[1:]), np.nan)])
    identifiers = pd.Series([f"{index:04d}" for index in range(len(fixtures))], dtype="string")
    num_columns = len(model.input_columns)
    source = pd.DataFrame(fixtures.reshape(-1, num_columns), columns=model.input_columns)
    source.insert(0, "ID", identifiers)
    order = np.arange(len(fixtures))[::-1]
    sample = pd.DataFrame({"ID": identifiers.iloc[order], OUTPUT_COLUMNS[1]: 0, OUTPUT_COLUMNS[2]: 0})

    expected_share, expected_evidence = model.predict(fixtures)
    with threadpool_limits(limits=2):
        share_features = model.window_features(windows)
        direct = np.clip(model.share_model.predict(share_features), 0, 1)
    np.testing.assert_allclose(expected_share[:-1], direct, rtol=0, atol=1e-12)
    with TemporaryDirectory(prefix="recorded-ridge-dryrun-") as tmp:
        directory = Path(tmp)
        source[["ID", *reversed(model.input_columns)]].to_csv(
            directory / "inputs.csv", index=False, float_format="%.17g"
        )
        sample.to_csv(directory / "sample.csv", index=False)
        start = perf_counter()
        write_submission(model, directory / "inputs.csv", directory / "sample.csv", directory / "result.csv")
        elapsed = perf_counter() - start
        scored = pd.read_csv(directory / "result.csv", dtype={"ID": "string"})
    assert scored.columns.tolist() == OUTPUT_COLUMNS
    np.testing.assert_array_equal(scored["ID"], identifiers.iloc[order])
    np.testing.assert_allclose(scored["share_added_vessel"], expected_share[order], rtol=0, atol=1e-12)
    np.testing.assert_allclose(scored["score_added_vessel"], expected_evidence[order], rtol=0, atol=1e-12)
    report = {
        "inputs": "Recorded development windows and an all-missing fixture",
        "rows": len(scored),
        "acoustic_columns": num_columns,
        "checks": ["schema", "reordered acoustic columns", "sample ID order", "leading zeros",
                   "missing values", "empty-window defaults", "finite bounded predictions"],
        "bundle_sha256": sha256(bundle / "run.json"),
        "csv_inference_seconds": elapsed,
    }
    destination = project_root / "outputs/validation/submission_dry_run.json"
    destination.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return destination


if __name__ == "__main__":
    root = Path.cwd()
    package, development = prepare(root)
    print(package)
    print(dry_run(root, package, development))
