"""Describe unaugmented sound at sites and recorders held out of model development."""

from importlib.metadata import version
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.acoustic_regression import (
    BAND_COLUMNS, TRAIN_SITES, VALIDATION_SITES, WINDOW_MINUTES,
    _sample_background_windows, linear_band_energy,
)
from src.acoustic_validation import (
    ACOUSTICS, DEVELOPMENT_BACKGROUNDS, FINAL_BACKGROUND, background_window_ids,
)
from src.freeze_nmf import sha256
from src.recorded_submission import SUBMISSION_BUNDLE, load_submission

FIELD_FILES = {
    "Richards Bay": "01_Richards_Bay.parquet",
    "St Francis": "07_St_Francis.parquet",
}
SITE_COLORS = {"Richards Bay": "#0072a8", "St Francis": "#c65216"}
MINIMUM_COVERAGE = 0.50
DAYS_PER_RECORDER = 60
WINDOWS_PER_DAY = 8
FIELD_SEED = 20261130
BOOTSTRAP_REPLICATES = 2000
COASTLINE = Path("data/external/natural_earth/ne_110m_coastline.geojson")
SUMMARY_MEASURES = ["relative_export_db", "ridge_response", "addition_evidence"]


def evenly_spaced(values, limit):
    positions = np.linspace(0, len(values) - 1, min(len(values), limit)).round().astype(int)
    return values.iloc[positions]


def choose_windows(candidates, eligible_counts):
    """Spread a bounded sample across export days and within-day candidate times."""
    candidates = candidates.sort_values(["recorder", "window_start"]).assign(
        date=lambda rows: rows["window_start"].dt.normalize()
    )
    days = candidates[["recorder", "date"]].drop_duplicates()
    eligible_counts.append(candidates.groupby("recorder").agg(
        eligible_windows=("window_start", "size"), eligible_days=("date", "nunique"),
    ))
    selected_days = pd.concat([
        evenly_spaced(group, DAYS_PER_RECORDER) for _, group in days.groupby("recorder", sort=False)
    ])
    available = candidates.merge(selected_days, on=["recorder", "date"], validate="many_to_one")
    return pd.concat([
        evenly_spaced(group, WINDOWS_PER_DAY)
        for _, group in available.groupby(["recorder", "date"], sort=False)
    ])


def common_band_levels(levels, observed):
    """Compute window and minute levels from complete vectors of the same 25 bands."""
    complete_minutes = observed.all(axis=2)
    energy = linear_band_energy(levels, observed).mean(axis=2)
    minute_count = complete_minutes.sum(axis=1)
    window_mean = np.full(len(levels), np.nan)
    np.divide(
        np.where(complete_minutes, energy, 0.0).sum(axis=1), minute_count,
        out=window_mean, where=minute_count > 0,
    )
    minute_db = 10 * np.log10(np.where(complete_minutes, energy, np.nan))
    return 10 * np.log10(window_mean), minute_db, minute_count


def summarize_sites(rows, daily, rng):
    """Estimate conditional intervals by resampling recorder-weeks within each recorder."""
    sites = []
    for site, days in daily.groupby("site_name", sort=False):
        sample = rows.loc[rows["site_name"].eq(site)]
        totals = np.zeros((BOOTSTRAP_REPLICATES, len(SUMMARY_MEASURES)))
        counts = np.zeros_like(totals)
        for _, recorder_days in days.groupby("recorder", sort=False):
            weekly = recorder_days.groupby("week")[SUMMARY_MEASURES]
            weeks = rng.integers(0, weekly.ngroups, size=(BOOTSTRAP_REPLICATES, weekly.ngroups))
            totals += weekly.sum().to_numpy()[weeks].sum(axis=1)
            counts += weekly.count().to_numpy()[weeks].sum(axis=1)
        boot_means = np.full_like(totals, np.nan)
        np.divide(totals, counts, out=boot_means, where=counts > 0)
        intervals = np.nanquantile(boot_means, [0.025, 0.975], axis=0)
        summary = {
            "site_name": site,
            "recorders": days["recorder"].nunique(),
            "recorder_days": len(days),
            "recorder_weeks": days.groupby(["recorder", "week"]).ngroups,
            "windows": len(sample),
            "complete_windows": int(sample["observed_fraction"].eq(1).sum()),
            "baseline_windows": int(sample["relative_export_db"].notna().sum()),
            "first_export_day": days["date"].min().date().isoformat(),
            "last_export_day": days["date"].max().date().isoformat(),
        }
        for index, measure in enumerate(SUMMARY_MEASURES):
            summary[measure] = days[measure].mean()
            summary[f"{measure}_lower"], summary[f"{measure}_upper"] = intervals[:, index]
        sites.append(summary)
    return pd.DataFrame(sites)


def paired_controls(levels, rows, model, rng):
    complete_selector = rows["observed_fraction"].eq(1)
    complete = levels[complete_selector]
    observed_scores = rows.loc[complete_selector, ["ridge_response", "addition_evidence"]]
    order = rng.permuted(np.broadcast_to(np.arange(WINDOW_MINUTES), complete.shape[:2]), axis=1)
    shuffled = complete[np.arange(len(complete))[:, None], order]
    masked = complete.copy()
    masked[:, 5:10, :] = np.nan
    results = []
    for name, changed in [("Minute shuffle", shuffled), ("Five-minute dropout", masked)]:
        responses = model.predict(changed)
        for measure, response in zip(observed_scores, responses, strict=True):
            difference = response - observed_scores[measure].to_numpy()
            results.append({
                "control": name, "measure": measure, "pairs": len(difference),
                "median_change": np.median(difference),
                "median_absolute_change": np.median(np.abs(difference)),
                "p90_absolute_change": np.quantile(np.abs(difference), 0.90),
            })
    return pd.DataFrame(results)


def select_cases(rows):
    complete = rows.loc[rows["observed_fraction"].eq(1)]
    gappy = rows.loc[rows["observed_fraction"].lt(1) & rows["relative_export_db"].notna()]
    quiet = (complete["relative_export_db"] - complete["relative_export_db"].quantile(0.1)).abs()
    transient = (complete["minute_contrast_db"] - complete["minute_contrast_db"].quantile(0.95)).abs()
    gap = (gappy["observed_fraction"] - 0.7).abs()
    chosen = [quiet.idxmin(), transient.idxmin(), gap.idxmin()]
    return rows.loc[chosen].assign(case=["Quiet window", "Transient window", "Recording gaps"])


def plot_activity(coastline, sites, monthly, destination):
    fig = plt.figure(figsize=(9.0, 3.55), layout="constrained")
    grid = fig.add_gridspec(2, 2, width_ratios=(1, 1.38), wspace=0.08)
    location = fig.add_subplot(grid[:, 0])
    relative = fig.add_subplot(grid[0, 1])
    response = fig.add_subplot(grid[1, 1], sharex=relative)
    for feature in json.loads(coastline.read_text(encoding="utf-8"))["features"]:
        geometry = feature["geometry"]
        lines = [geometry["coordinates"]] if geometry["type"] == "LineString" else geometry["coordinates"]
        for line in lines:
            points = np.asarray(line)
            location.plot(points[:, 0], points[:, 1], color="#626b75", lw=0.85)
    scale_latitude = -35.55
    scale_degrees = 200 / (111.2 * np.cos(np.deg2rad(scale_latitude)))
    location.plot([17, 17 + scale_degrees], [scale_latitude, scale_latitude], color="#283139", lw=1.3)
    location.text(17 + scale_degrees / 2, scale_latitude + 0.24, "200 km", ha="center", fontsize=8)
    for site in sites.itertuples(index=False):
        color = SITE_COLORS[site.site_name]
        longitude, latitude = site.longitude_candidate, site.latitude_candidate
        is_richards_bay = site.site_name == "Richards Bay"
        marker = "o" if is_richards_bay else "s"
        location.scatter(longitude, latitude, s=44, color=color, marker=marker, zorder=3, edgecolor="white", lw=0.6)
        offset = (-8, 8) if is_richards_bay else (7, -19)
        location.annotate(
            f"{site.site_name}\n{site.recorder_days} recorder-days",
            (longitude, latitude), xytext=offset, textcoords="offset points",
            fontsize=9, color=color, ha="right" if is_richards_bay else "left",
        )
        group = monthly.loc[monthly["site_name"].eq(site.site_name)]
        for axis, measure in [(relative, "relative_export_db"), (response, "ridge_response")]:
            axis.scatter(group["month"], group[measure], color=color, marker=marker, s=14, alpha=0.86)

    location.set(xlim=(16.1, 37), ylim=(-36.3, -24.8), xlabel="Longitude (°E)", ylabel="Latitude (°)")
    location.set_aspect(1 / np.cos(np.deg2rad(-31)))
    location.set_title("Held-out recording sites", loc="left", fontweight="bold")
    relative.set_title("Observed months by export clock", loc="left", fontweight="bold")
    relative.axhline(0, lw=0.8, color="#88929b", linestyle="--", zorder=0)
    relative.set_ylabel("Relative level (dB)")
    relative.tick_params(labelbottom=False)
    response.set(ylim=(-0.02, 1.02), ylabel="Ridge response", xlabel="Export year")
    response.xaxis.set_major_locator(mdates.YearLocator(2))
    response.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    for axis in (relative, response):
        axis.grid(axis="y", alpha=0.22)
        axis.spines[["top", "right"]].set_visible(False)
    fig.savefig(destination, dpi=220, facecolor="white")
    plt.close(fig)


def plot_cases(cases, levels, minute_db, destination):
    fig, axes = plt.subplots(
        2, 3, figsize=(9.2, 3.85), sharex=True, sharey="row",
        gridspec_kw={"height_ratios": [2, 1]}, layout="constrained",
    )
    finite = levels[cases.index]
    lower, upper = np.nanpercentile(finite, [2, 98])
    palette = plt.colormaps["viridis"].with_extremes(bad="#d0d5d9")
    for index, (row_id, row) in enumerate(cases.iterrows()):
        heatmap, trace = axes[:, index]
        image = heatmap.imshow(
            levels[row_id].T, origin="lower", aspect="auto", interpolation="nearest",
            cmap=palette, vmin=lower, vmax=upper,
        )
        heatmap.set_title(
            f"{row['case']} · {row['site_name']}\n"
            f"{row['window_start']:%Y-%m-%d %H:%M} · Ridge {row['ridge_response']:.2f}",
            loc="left", fontsize=9,
        )
        trace.plot(
            np.arange(WINDOW_MINUTES), minute_db[row_id] - row["recorder_reference_db"],
            color=SITE_COLORS[row["site_name"]], lw=1.5, marker=".", ms=4,
        )
        trace.axhline(0, lw=0.75, color="#87929c", linestyle="--")
        trace.grid(axis="y", alpha=0.22)
        trace.set(xlabel="Minute slot (zero-based)", xticks=[0, 4, 9, 14])
    axes[0, 0].set(yticks=[0, 5, 10, 15, 20, 24], yticklabels=["32", "100", "316", "1k", "3.2k", "7.9k"])
    axes[0, 0].set_ylabel("Band centre (Hz)")
    axes[1, 0].set_ylabel("Relative level (dB)")
    fig.colorbar(image, ax=axes[0], label="Export band level (dB)", shrink=0.92, extend="both")
    fig.savefig(destination, dpi=205, facecolor="white")
    plt.close(fig)


def analyze(project_root):
    archive = project_root / ACOUSTICS.parent
    station_path = archive / "stations.csv"
    recorder_path = archive / "recorders.csv"
    stations = pd.read_csv(station_path)
    recorders = pd.read_csv(recorder_path)
    used_files = (*TRAIN_SITES, *VALIDATION_SITES, *DEVELOPMENT_BACKGROUNDS.values(), FINAL_BACKGROUND)
    used_site_ids = {int(filename.split("_")[0]) for filename in used_files}
    used_recorders = set(recorders.loc[recorders["site"].str.split().str[0].astype(int).isin(used_site_ids), "recorder"])
    bundle = project_root / "models" / SUBMISSION_BUNDLE
    model = load_submission(bundle)
    if model.settings["band_columns"] != BAND_COLUMNS or model.settings["window_minutes"] != WINDOW_MINUTES:
        raise ValueError("The field windows and frozen model use different acoustic grids.")

    rows_by_site, levels_by_site, eligible = [], [], []
    for site_name, filename in FIELD_FILES.items():
        levels, rows = _sample_background_windows(
            project_root / ACOUSTICS / filename, rng=None,
            select_windows=lambda candidates: choose_windows(candidates, eligible),
            minimum_observed_fraction=MINIMUM_COVERAGE,
        )
        expected_site = stations.loc[stations["site_name"].eq(site_name), "site"].item()
        expected_recorders = set(recorders.loc[recorders["site"].eq(expected_site), "recorder"])
        assert set(rows["site"]) == {expected_site}
        assert int(expected_site.split()[0]) not in used_site_ids
        assert set(rows["recorder"]) == expected_recorders
        assert expected_recorders.isdisjoint(used_recorders)
        rows_by_site.append(rows.assign(site_name=site_name, background_file=filename))
        levels_by_site.append(levels)
    rows = pd.concat(rows_by_site, ignore_index=True)
    levels = np.concatenate(levels_by_site)
    rows.insert(0, "window_id", background_window_ids(rows))
    assert rows["window_id"].is_unique
    observed = np.isfinite(levels)
    np.testing.assert_array_equal(observed.sum(axis=(1, 2)), rows["observed_cells"])

    rows["level_export_db"], minute_db, rows["complete_minutes"] = common_band_levels(levels, observed)
    rows["recorder_reference_db"] = rows.groupby("recorder")["level_export_db"].transform("median")
    rows["relative_export_db"] = rows["level_export_db"] - rows["recorder_reference_db"]
    rows["observed_fraction"] = observed.mean(axis=(1, 2))
    rows["ridge_response"], rows["addition_evidence"] = model.predict(levels)
    valid_level = rows["complete_minutes"].gt(0).to_numpy()
    rows["minute_contrast_db"] = np.nan
    rows.loc[valid_level, "minute_contrast_db"] = np.nanmax(
        minute_db[valid_level], axis=1
    ) - np.nanmedian(minute_db[valid_level], axis=1)

    daily = rows.groupby(["site_name", "recorder", "date"], sort=False)[SUMMARY_MEASURES].mean().reset_index()
    daily["week"] = daily["date"].dt.to_period("W-SUN").dt.start_time
    daily["month"] = daily["date"].dt.to_period("M").dt.start_time
    monthly = daily.groupby(["site_name", "month"], sort=True).agg(
        **{measure: (measure, "mean") for measure in SUMMARY_MEASURES},
        recorder_days=("date", "size"),
    ).reset_index()
    rng = np.random.default_rng(FIELD_SEED)
    sites = summarize_sites(rows, daily, rng).merge(
        stations[["site_name", "latitude_candidate", "longitude_candidate"]],
        on="site_name", validate="one_to_one",
    )
    controls = paired_controls(levels, rows, model, np.random.default_rng(FIELD_SEED + 1))
    cases = select_cases(rows)

    outputs = project_root / "outputs/writeup"
    figures = project_root / "writeup/figures"
    outputs.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    coastline = project_root / COASTLINE
    plot_activity(coastline, sites, monthly, figures / "field_activity.png")
    plot_cases(cases, levels, minute_db, outputs / "field_cases.png")
    coverage = pd.concat(eligible).reset_index().merge(
        rows.groupby("recorder").agg(sampled_windows=("window_id", "size"), sampled_days=("date", "nunique")),
        on="recorder", validate="one_to_one",
    )
    for name, frame in [
        ("windows", rows), ("daily", daily), ("monthly", monthly), ("sites", sites),
        ("controls", controls), ("cases", cases), ("coverage", coverage),
    ]:
        frame.to_csv(outputs / f"field_{name}.csv", index=False, float_format="%.10g")
    manifest = {
        "selection": {
            "minimum_coverage": MINIMUM_COVERAGE, "days_per_recorder": DAYS_PER_RECORDER,
            "windows_per_day": WINDOWS_PER_DAY, "clock": "original acoustic export",
        },
        "controls": {"seed": FIELD_SEED + 1, "dropout_zero_based_slots": list(range(5, 10))},
        "bootstrap": {"seed": FIELD_SEED, "replicates": BOOTSTRAP_REPLICATES, "unit": "recorder-week"},
        "package_versions": {
            name: version(name) for name in ("numpy", "pandas", "pyarrow", "matplotlib", "scikit-learn")
        },
        "inputs": {
            path.relative_to(project_root).as_posix(): sha256(path) for path in (
                *(project_root / ACOUSTICS / filename for filename in FIELD_FILES.values()),
                station_path, recorder_path, coastline, bundle / "run.json",
            )
        },
        "coastline_source": "Natural Earth 1:110m coastline v5.1.2",
    }
    (outputs / "field_run.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(sites.to_string(index=False))
    print(controls.to_string(index=False))
    print(cases[["case", "window_id", "observed_fraction", "relative_export_db", "ridge_response"]].to_string(index=False))


if __name__ == "__main__":
    analyze(Path(__file__).resolve().parents[1])
