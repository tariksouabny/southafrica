"""Score the frozen selection once on the reserved station and recording dates."""

import argparse
from datetime import datetime
import json
from pathlib import Path
from urllib.error import HTTPError

import numpy as np
import pandas as pd

from src.acoustic_regression import _sample_background_windows, validation_scores
from src.acoustic_validation import (
    ACOUSTICS,
    EVALUATION_SEED,
    FINAL_BACKGROUND,
    _background_choice,
    background_window_ids,
    error_slices,
    load_frozen,
    load_reference_waveforms,
    mix_recorded_windows,
    prediction_table,
)
from src.fetch_hearmyship import (
    CATALOGUE, FINAL_DAYS, _clip_url, _get_json, fetch_clip, restore_published_recordings,
)
from src.freeze_nmf import sha256, staged_artifacts
from src.nmf_development import SELECTED_NAME, predict_selected, read_selection


def _locked_development(project_root):
    frozen = load_frozen(project_root)
    selection_directory = project_root / "models" / SELECTED_NAME
    selected = read_selection(selection_directory, frozen)
    output_dir = project_root / "outputs/validation"
    if sha256(output_dir / "recorded_predictions.csv") != selected["development_predictions_sha256"]:
        raise ValueError("Development predictions changed after selection.")
    return frozen, selection_directory, selected, output_dir


def download_reserved(project_root):
    _, _, _, output_dir = _locked_development(project_root)
    evaluation = json.loads((output_dir / "evaluation.json").read_text(encoding="utf-8"))
    directory = project_root / "data/external/hearmyship"
    destination = directory / "final_recordings.csv"
    if destination.exists():
        return destination
    if restore_published_recordings(project_root, destination, "final_holdout"):
        return destination
    index = pd.read_csv(directory / "recordings.csv", keep_default_na=False)
    selected = index.loc[index["split"].eq("final_holdout")]
    assert selected["reference_id"].tolist() == evaluation["reserved_passage_recordings"]
    taken = set(index["reference_id"])
    catalogue = None
    rows = []
    for row in selected.to_dict(orient="records"):
        planned = row["reference_id"]
        try:
            clip = fetch_clip(directory, row)
        except HTTPError as error:
            if error.code != 404:
                raise
            if catalogue is None:
                catalogue = _get_json(CATALOGUE)
            target = datetime.fromisoformat(row["capture_time"])
            alternatives = sorted(
                (item for item in catalogue if item.get("sound")
                 and item["time"].startswith(row["recording_group"])),
                key=lambda item: (
                    abs((datetime.fromisoformat(item["time"]) - target).total_seconds()), item["id"]
                ),
            )
            for item in alternatives:
                reference_id = f"hearmyship:{item['id']}"
                if reference_id in taken:
                    continue
                replacement = dict(
                    row, reference_id=reference_id, capture_time=item["time"], category=item["category"],
                    filename=f"hearmyship_{item['id']}.wav", source_url=_clip_url(item["sound"]),
                )
                try:
                    clip = fetch_clip(directory, replacement)
                except HTTPError as retried:
                    if retried.code != 404:
                        raise
                    continue
                taken.add(reference_id)
                break
            else:
                raise ValueError(f"No available replacement within reserved date {row['recording_group']}.")
        rows.append(dict(clip, planned_reference_id=planned))
    pd.DataFrame(rows).to_csv(destination, index=False)
    return destination


def score_reserved(project_root):
    frozen, selection_directory, selected, output_dir = _locked_development(project_root)
    selection_digest = sha256(selection_directory / "selection.json")
    destination = output_dir / "final_holdout"
    if destination.exists():
        record = json.loads((destination / "run.json").read_text(encoding="utf-8"))
        if record["selection_sha256"] != selection_digest:
            raise ValueError("The final holdout has already been scored with a different selection.")
        return destination

    directory = project_root / "data/external/hearmyship"
    references = pd.read_csv(directory / "final_recordings.csv", keep_default_na=False)
    evaluation = json.loads((output_dir / "evaluation.json").read_text(encoding="utf-8"))
    assert references["planned_reference_id"].tolist() == evaluation["reserved_passage_recordings"]
    assert set(references["recording_group"]) == set(FINAL_DAYS)
    assert references["reference_id"].is_unique
    assert references["sha256"].is_unique
    references["fold"] = references["recording_group"].map({day: i for i, day in enumerate(FINAL_DAYS)})

    band_count = len(frozen.settings["preprocessing"]["band_columns"])
    profiles, references = load_reference_waveforms(directory, references, band_count)
    rng = np.random.default_rng(EVALUATION_SEED + 1)
    background_file = project_root / ACOUSTICS / FINAL_BACKGROUND
    windows, rows = _sample_background_windows(
        background_file, rng,
        select_windows=lambda candidates: _background_choice(candidates, rng, set(), len(FINAL_DAYS)),
    )
    rows = rows.assign(cohort="Saldanha Bay final holdout", background_file=FINAL_BACKGROUND)
    rows.insert(0, "window_id", background_window_ids(rows))
    development = pd.read_csv(output_dir / "recorded_predictions.csv")
    assert set(rows["site"]).isdisjoint(
        set(frozen.training["site"]) | set(frozen.development["site"]) | set(development["site"])
    )
    assert set(references["reference_id"]).isdisjoint(development["reference_id"])
    development_recordings = pd.read_csv(output_dir / "used_recordings.csv")
    assert set(references["sha256"]).isdisjoint(development_recordings["sha256"])
    mixed_db, rows = mix_recorded_windows(frozen, windows, rows, profiles, references, rng)
    predictions = frozen.predict(mixed_db)
    predictions["Selected"] = predict_selected(selection_directory, selected, frozen, mixed_db, predictions)
    scores = validation_scores(rows["true_share"], predictions)
    cases = prediction_table(rows, predictions)
    slices = error_slices(cases, tuple(predictions), ("strength", "coverage", "recording_group"))

    with staged_artifacts(destination) as staging:
        scores.to_csv(staging / "scores.csv", float_format="%.17g")
        cases.to_csv(staging / "predictions.csv", index=False, float_format="%.17g")
        slices.to_csv(staging / "grouped_errors.csv", index=False)
        references.to_csv(staging / "recordings.csv", index=False)
        record = {
            "selection_sha256": selection_digest,
            "selected_model": selected["name"],
            "seed": EVALUATION_SEED + 1,
            "windows": len(cases),
            "background_periods": int(cases["background_group"].nunique()),
            "passage_recordings": int(references["reference_id"].nunique()),
            "recording_dates": list(FINAL_DAYS),
            "background_source": FINAL_BACKGROUND,
            "background_sha256": sha256(background_file),
        }
        (staging / "run.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="Retrieve the reserved public WAVs.")
    args = parser.parse_args()
    if args.download:
        print(download_reserved(Path.cwd()))
    else:
        report = score_reserved(Path.cwd())
        print(report)
        print(pd.read_csv(report / "scores.csv").round(5).to_string(index=False))
