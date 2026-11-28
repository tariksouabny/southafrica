"""Score competition-format windows with the frozen Recorded Ridge package."""

import argparse
from dataclasses import dataclass
from pathlib import Path
import runpy

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src.freeze_nmf import verify_bundle

SUBMISSION_BUNDLE = "recorded_ridge_submission_v1"
OUTPUT_COLUMNS = ["ID", "share_added_vessel", "score_added_vessel"]


@dataclass(frozen=True)
class RecordedSubmission:
    settings: dict
    window_features: object
    share_model: object
    evidence_model: object

    @property
    def input_columns(self):
        return [
            f"m{minute:02d}_{band}"
            for minute in range(1, self.settings["window_minutes"] + 1)
            for band in self.settings["band_columns"]
        ]

    def predict(self, windows_db):
        observed = np.isfinite(windows_db).any(axis=(1, 2))
        share = np.full(len(windows_db), self.settings["empty_window_share"])
        evidence = np.full(len(windows_db), self.settings["empty_window_evidence"])
        if observed.any():
            features = self.window_features(windows_db[observed])
            with threadpool_limits(limits=2):
                share[observed] = np.clip(self.share_model.predict(features), 0, 1)
                evidence[observed] = self.evidence_model.predict_proba(features)[:, 1]
        return share, evidence

    def score_csv(self, windows_path, sample_path):
        columns = self.input_columns
        inputs = pd.read_csv(
            windows_path, dtype={"ID": "string"}, keep_default_na=False,
            na_values={column: [""] for column in columns},
        )
        sample = pd.read_csv(sample_path, dtype={"ID": "string"}, keep_default_na=False)
        if set(inputs.columns) != {"ID", *columns}:
            raise ValueError("The input CSV must contain the ID and the 375 expected acoustic columns.")
        if sample.columns.tolist() != OUTPUT_COLUMNS:
            raise ValueError("The sample CSV has unexpected columns.")
        for frame in (inputs, sample):
            if frame.empty or not frame["ID"].is_unique or frame["ID"].str.strip().eq("").any():
                raise ValueError("Both input files must contain unique, nonempty IDs.")
        if set(inputs["ID"]) != set(sample["ID"]):
            raise ValueError("The input and sample IDs differ.")

        ordered = inputs.set_index("ID").loc[sample["ID"], columns]
        windows_db = ordered.to_numpy(dtype=float).reshape(
            -1, self.settings["window_minutes"], len(self.settings["band_columns"])
        )
        share, evidence = self.predict(windows_db)
        predictions = np.column_stack([share, evidence])
        if not np.isfinite(predictions).all() or ((predictions < 0) | (predictions > 1)).any():
            raise ValueError("The models produced a non-finite or out-of-range prediction.")
        return pd.DataFrame({
            "ID": sample["ID"],
            "share_added_vessel": share,
            "score_added_vessel": evidence,
        })


def load_submission(bundle):
    bundle = Path(bundle)
    settings = verify_bundle(bundle)
    inference = runpy.run_path(str(bundle / "features.py"))
    evidence = joblib.load(bundle / "evidence.joblib")
    if evidence.classes_.tolist() != [0, 1]:
        raise ValueError("Expected a fitted binary evidence classifier.")
    return RecordedSubmission(
        settings, inference["_window_features"], joblib.load(bundle / "share.joblib"), evidence
    )


def write_submission(model, windows_path, sample_path, destination):
    predictions = model.score_csv(windows_path, sample_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("x", encoding="utf-8", newline="") as output:
        predictions.to_csv(output, index=False, float_format="%.17g")
    return predictions


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("windows", type=Path)
    parser.add_argument("sample", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--bundle", type=Path, default=Path("models") / SUBMISSION_BUNDLE)
    arguments = parser.parse_args()
    rows = write_submission(
        load_submission(arguments.bundle), arguments.windows, arguments.sample, arguments.output
    )
    print(f"Saved {len(rows)} predictions to {arguments.output}")
