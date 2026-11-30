"""Download the preselected public HearMyShip development clips."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.error import HTTPError
from urllib.parse import quote, urljoin, urlparse
from urllib.request import urlopen

import pandas as pd

PROVIDER = "https://hearmyship.fer.hr/"
CATALOGUE = urljoin(PROVIDER, "api/vessels-download?page=all")
DOI = "10.57760/sciencedb.13099"
RIGHTS_RECORD = f"https://api.datacite.org/dois/{DOI}"
DEVELOPMENT_DAYS = ("2023-08-02", "2023-08-09", "2023-08-21", "2023-09-01")
FINAL_DAYS = ("2023-09-05", "2023-09-06")
PUBLISHED_MANIFESTS = Path("writeup/inputs/hearmyship")


def _get_json(url):
    with urlopen(url, timeout=60) as response:
        return json.load(response)


def _clip_url(pointer):
    url = urljoin(PROVIDER, quote(pointer.replace("\\", "/"), safe="/%"))
    if urlparse(url).netloc != urlparse(PROVIDER).netloc:
        raise ValueError("Unexpected audio host in the provider catalogue.")
    return url


def fetch_clip(directory, row):
    if urlparse(row["source_url"]).netloc != urlparse(PROVIDER).netloc:
        raise ValueError("Unexpected audio host.")
    path = directory / row["filename"]
    expected = row.get("sha256")
    if not path.exists():
        with urlopen(row["source_url"], timeout=60) as response:
            content = response.read(32 * 1024**2 + 1)
        if (
            len(content) > 32 * 1024**2
            or content[:4] != b"RIFF"
            or content[8:12] != b"WAVE"
            or len(content) < int.from_bytes(content[4:8], "little") + 8
        ):
            raise ValueError(f"Unexpected WAV data for {row['reference_id']}.")
        if expected and hashlib.sha256(content).hexdigest() != expected:
            raise ValueError(f"Downloaded WAV checksum differs for {row['reference_id']}.")
        with path.open("xb") as output:
            output.write(content)
    with path.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    if expected and digest != expected:
        raise ValueError(f"Local WAV checksum differs for {row['reference_id']}.")
    return dict(row, sha256=digest)


def _select_day(directory, rows):
    selected = []
    used = set()
    for index in range(4):
        nominal = index * (len(rows) - 1) // 3
        if rows[nominal]["split"] == "final_holdout":
            selected.append(rows[nominal])
            continue
        # Recover stale catalogue links using the nearest available entry that day.
        order = sorted(range(len(rows)), key=lambda candidate: (abs(candidate - nominal), candidate))
        for position in order:
            if position in used:
                continue
            try:
                clip = fetch_clip(directory, rows[position])
            except HTTPError as error:
                if error.code != 404:
                    raise
                continue
            selected.append(clip)
            used.add(position)
            break
        else:
            raise ValueError(f"Could not retrieve four clips for {rows[nominal]['recording_group']}.")
    return selected


def restore_published_recordings(project_root, destination, split):
    """Restore the exact references used by the paper when a manifest is included."""
    manifest = project_root / PUBLISHED_MANIFESTS / destination.name
    if not manifest.is_file():
        return False

    table = pd.read_csv(manifest, keep_default_na=False)
    required = table.loc[table["split"].eq(split)].to_dict(orient="records")
    if not required:
        raise ValueError(f"No published references for {split}.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=4) as workers:
        list(workers.map(lambda row: fetch_clip(destination.parent, row), required))
    with TemporaryDirectory(dir=destination.parent) as staging:
        copy = Path(staging) / destination.name
        copy.write_bytes(manifest.read_bytes())
        copy.replace(destination)
    return True


def fetch(project_root):
    directory = project_root / "data/external/hearmyship"
    manifest_path = directory / "recordings.csv"
    if manifest_path.exists():
        return manifest_path
    if restore_published_recordings(project_root, manifest_path, "development"):
        return manifest_path

    rights = _get_json(RIGHTS_RECORD)["data"]["attributes"]
    licence = next(
        entry for entry in rights["rightsList"] if entry.get("rightsIdentifier", "").lower() == "cc0-1.0"
    )
    catalogue = _get_json(CATALOGUE)
    days_to_select = []
    for split, days in (("development", DEVELOPMENT_DAYS), ("final_holdout", FINAL_DAYS)):
        for fold, day in enumerate(days):
            candidates = sorted(
                (row for row in catalogue if row.get("sound") and row["time"].startswith(day)),
                key=lambda row: (row["time"], row["id"]),
            )
            if len(candidates) < 4:
                raise ValueError(f"Catalogue has fewer than four clips for {day}.")
            rows = []
            for item in candidates:
                rows.append({
                    "split": split,
                    "fold": fold if split == "development" else -1,
                    "recording_group": day,
                    "reference_id": f"hearmyship:{item['id']}",
                    "capture_time": item["time"],
                    "category": item["category"],
                    "filename": f"hearmyship_{item['id']}.wav",
                    "source_url": _clip_url(item["sound"]),
                    "dataset_version": rights["version"],
                    "dataset_doi": DOI,
                    "licence": licence["rightsIdentifier"],
                    "licence_url": licence["rightsUri"],
                })
            days_to_select.append(rows)

    directory.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=4) as workers:
        selected = [row for day in workers.map(lambda rows: _select_day(directory, rows), days_to_select) for row in day]
    (directory / "source.json").write_text(json.dumps({
        "provider": PROVIDER,
        "catalogue": CATALOGUE,
        "rights_record": RIGHTS_RECORD,
        "version": rights["version"],
        "rights": licence,
        "selection": "Four spaced entries per date; stale links replaced by the nearest available entry on that date",
    }, indent=2) + "\n", encoding="utf-8")
    pd.DataFrame(selected).to_csv(manifest_path, index=False)
    return manifest_path


if __name__ == "__main__":
    print(fetch(Path.cwd()))
