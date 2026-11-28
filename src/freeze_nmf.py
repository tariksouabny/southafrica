"""Reproduce and archive the selected Bird Island development run."""

import ast
from contextlib import contextmanager, redirect_stdout
import hashlib
from importlib.metadata import version
import inspect
from io import StringIO
import json
from pathlib import Path
import platform
from shutil import rmtree
from uuid import uuid4

import joblib
import nbformat
import numpy as np
from threadpoolctl import threadpool_limits

from src import acoustic_regression as regression

BUNDLE_NAME = "nmf_bird_island_v1"
EXPECTED_NMF_RMSE = 0.13277018115674616
EXPECTED_RIDGE_RMSE = 0.16177755937401406
ORIGINAL_NOTEBOOK = "04d_nmf_source_separation.ipynb"


def sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


@contextmanager
def staged_artifacts(destination):
    """Publish a new artifact folder while inheriting the project's permissions."""
    destination = destination.absolute()
    parent = destination.parent
    if parent.resolve() != parent or destination.exists():
        raise ValueError(f"Expected a new artifact folder under {parent}.")
    staging = parent / f".{destination.name}_{uuid4().hex}"
    staging.mkdir()
    try:
        yield staging
        if staging.resolve() != staging or destination.resolve() != destination:
            raise ValueError("Artifact paths changed while producing the archive.")
        staging.rename(destination)
    finally:
        if staging.is_dir() and staging.resolve() == staging and staging.parent == parent:
            rmtree(staging)


def verify_bundle(bundle):
    manifest = json.loads((bundle / "run.json").read_text(encoding="utf-8"))
    for filename, expected in manifest["artifacts"].items():
        if sha256(bundle / filename) != expected:
            raise ValueError(f"Frozen artifact changed: {filename}")
    return manifest


def window_manifest(partition, split, addition_seed):
    manifest = partition.background_windows.copy()
    timestamp = manifest["window_start"].dt.strftime("%Y-%m-%dT%H:%M:%S")
    manifest.insert(0, "window_id", manifest["site"] + "|" + manifest["recorder"] + "|" + timestamp)
    draw_group = ".".join(str(key) for key in addition_seed.spawn_key)
    manifest["reference_id"] = [
        f"analytic:{addition_seed.entropy}:{draw_group}:{index}" if share > 0 else ""
        for index, share in enumerate(partition.target)
    ]
    manifest["split"] = split
    manifest["true_share"] = partition.target
    if partition.source_energies is not None:
        manifest["background_energy"] = partition.source_energies.background.sum(axis=(1, 2))
        manifest["added_energy"] = partition.source_energies.addition.sum(axis=(1, 2))
    return manifest


def _frozen_inference_source(notebook):
    for cell in notebook.cells:
        if cell.cell_type == "code":
            functions = [node for node in ast.parse(cell.source).body if isinstance(node, ast.FunctionDef)]
            for node in functions:
                if node.name == "estimate_added_share":
                    predictor = ast.get_source_segment(cell.source, node)
                    return "\n\n".join([
                        '"""Inference code captured from the selected development run."""',
                        "import numpy as np\nimport pandas as pd\nfrom scipy.optimize import nnls",
                        f"BAND_COLUMNS = {regression.BAND_COLUMNS!r}",
                        inspect.getsource(regression.linear_band_energy),
                        inspect.getsource(regression._window_features),
                        predictor,
                    ]) + "\n"
    raise ValueError("The selected notebook is missing its NMF estimator.")


def freeze(project_root):
    project_root = project_root.resolve()
    destination = project_root / "models" / BUNDLE_NAME
    if destination.exists():
        verify_bundle(destination)
        return destination

    notebook_path = project_root / "notebooks" / ORIGINAL_NOTEBOOK
    notebook = nbformat.read(notebook_path, as_version=4)
    scope = {}
    with redirect_stdout(StringIO()):
        for cell in notebook.cells:
            if cell.cell_type == "code" and "fig.savefig" not in cell.source:
                exec(compile(cell.source, str(notebook_path), "exec"), scope)
    train, development = scope["train"], scope["validation"]
    nmf_predictions, ridge_predictions = scope["nmf_predictions"], scope["predictions"]["Ridge"]
    comparison = scope["comparison"]
    np.testing.assert_allclose(
        comparison.loc[["NMF", "Ridge"], "RMSE"],
        [EXPECTED_NMF_RMSE, EXPECTED_RIDGE_RMSE],
        rtol=0,
        atol=1e-12,
    )
    with threadpool_limits(limits=2):
        ridge = regression.make_ridge_model().fit(train.features, train.target)
        np.testing.assert_allclose(ridge.predict(development.features), ridge_predictions, rtol=0, atol=1e-12)

    train_seed, development_seed = np.random.SeedSequence(regression.DEMO_SEED).spawn(2)
    train_addition_seed = train_seed.spawn(2)[1]
    development_addition_seed = development_seed.spawn(2)[1]
    acoustics = project_root / "data/raw/South_African_Real_Acoustics/acoustics"
    # Reconstruct the development labels for the archive after scoring the mixtures.
    audited_development = regression._build_partition(
        acoustics, regression.VALIDATION_SITES,
        np.random.SeedSequence(regression.DEMO_SEED).spawn(2)[1], keep_sources=True,
    )
    np.testing.assert_array_equal(audited_development.target, development.target)
    np.testing.assert_array_equal(audited_development.windows_db, development.windows_db)

    training_rows = window_manifest(train, "train", train_addition_seed)
    development_rows = window_manifest(
        audited_development, "bird_island_development", development_addition_seed
    ).assign(
        nmf_prediction=nmf_predictions,
        ridge_raw_prediction=ridge_predictions,
        ridge_prediction=np.clip(ridge_predictions, 0, 1),
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    with staged_artifacts(destination) as staging:
        (staging / ORIGINAL_NOTEBOOK).write_bytes(notebook_path.read_bytes())
        (staging / "acoustic_regression.py").write_bytes(Path(regression.__file__).read_bytes())
        (staging / "inference.py").write_text(_frozen_inference_source(notebook), encoding="utf-8")
        joblib.dump(ridge, staging / "ridge.joblib")
        np.savez_compressed(
            staging / "bases.npz",
            background_basis=scope["background_basis"],
            addition_basis=scope["addition_basis"],
            training_background_frames=np.argwhere(scope["complete_minutes"])[scope["sample"]],
        )
        np.savez_compressed(
            staging / "mixed_windows.npz",
            train_db=train.windows_db,
            train_observed=np.isfinite(train.windows_db),
            development_db=development.windows_db,
            development_observed=np.isfinite(development.windows_db),
        )
        training_rows.to_csv(staging / "training_windows.csv", index=False, float_format="%.17g")
        development_rows.to_csv(
            staging / "development_predictions.csv", index=False, float_format="%.17g"
        )
        source_files = [acoustics / name for name in (*regression.TRAIN_SITES, *regression.VALIDATION_SITES)]
        manifest = {
            "purpose": "Frozen artificial-addition benchmark. Bird Island is development data.",
            "python": platform.python_version(),
            "packages": {name: version(name) for name in (
                "numpy", "pandas", "pyarrow", "scipy", "scikit-learn", "joblib", "threadpoolctl"
            )},
            "seed": regression.DEMO_SEED,
            "seed_spawn_keys": {
                "train_background": [0, 0], "train_addition": [0, 1],
                "development_background": [1, 0], "development_addition": [1, 1],
            },
            "preprocessing": {
                "window_minutes": regression.WINDOW_MINUTES,
                "band_columns": regression.BAND_COLUMNS,
                "min_duration_seconds": regression.MIN_DURATION_SECONDS,
                "min_observed_fraction": regression.MIN_OBSERVED_FRACTION,
                "max_windows_per_site": regression.MAX_WINDOWS_PER_SITE,
                "clock": "export clock, floor to minute and quarter-hour, exclude duplicate recorder minutes",
                "db_to_energy": "10 ** (dB / 10) on finite cells",
                "solver_threads_at_fit": 2,
            },
            "nmf": {
                "background_components": 6, "addition_components": 4,
                "background_sample_size": 6000, "init": "nndsvda",
                "solver": "cd", "beta_loss": "frobenius", "tol": 1e-4, "max_iter": 800,
                "background_iterations": scope["background_iterations"],
                "addition_iterations": scope["addition_iterations"],
                "random_state": regression.DEMO_SEED,
                "nnls_maxiter": 100,
            },
            "ridge": {
                "alpha": regression.RIDGE_ALPHA,
                "preprocessing": ["median imputation", "standardization"],
                "features": train.features.columns.tolist(),
            },
            "source_sha256": {path.relative_to(project_root).as_posix(): sha256(path) for path in source_files},
            "metrics": comparison.to_dict(orient="index"),
            "artifacts": {path.name: sha256(path) for path in sorted(staging.iterdir())},
        }
        (staging / "run.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        verify_bundle(staging)
    return destination


if __name__ == "__main__":
    bundle = freeze(Path.cwd())
    print(bundle)
    print(json.dumps(verify_bundle(bundle)["metrics"], indent=2))
