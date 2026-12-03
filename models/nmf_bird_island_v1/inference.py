"""Inference code captured from the selected development run."""

import numpy as np
import pandas as pd
from scipy.optimize import nnls

BAND_COLUMNS = ['TOL_31.6', 'TOL_39.8', 'TOL_50.1', 'TOL_63.1', 'TOL_79.4', 'TOL_100', 'TOL_125.9', 'TOL_158.5', 'TOL_199.5', 'TOL_251.2', 'TOL_316.2', 'TOL_398.1', 'TOL_501.2', 'TOL_631', 'TOL_794.3', 'TOL_1000', 'TOL_1258.9', 'TOL_1584.9', 'TOL_1995.3', 'TOL_2511.9', 'TOL_3162.3', 'TOL_3981.1', 'TOL_5011.9', 'TOL_6309.6', 'TOL_7943.3']

def linear_band_energy(levels_db, observed):
    """Convert observed dB cells to relative linear energy for summation."""
    return np.where(observed, 10.0 ** (levels_db.astype(float) / 10), 0.0)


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


def estimate_added_share(windows_db, background_basis, addition_basis):
    basis = np.vstack([background_basis, addition_basis])
    observed = np.isfinite(windows_db)
    window_energies = linear_band_energy(windows_db, observed)
    estimates = np.empty(len(windows_db))

    for index, (window, window_mask) in enumerate(zip(window_energies, observed, strict=True)):
        measured_total = window.sum()
        if measured_total <= 0:
            raise ValueError("An energy share needs at least one observed band reading.")

        estimated_addition = 0.0
        for minute, minute_mask in zip(window, window_mask, strict=True):
            minute_total = minute.sum()
            if minute_total == 0:
                continue

            observed_basis = basis[:, minute_mask]
            weights, _ = nnls(observed_basis.T, minute[minute_mask] / minute_total, maxiter=100)
            energy_by_component = weights * observed_basis.sum(axis=1)
            fitted_total = energy_by_component.sum()
            if fitted_total > 0:
                fitted_addition = energy_by_component[len(background_basis):].sum()
                estimated_addition += minute_total * fitted_addition / fitted_total

        estimates[index] = estimated_addition / measured_total
    return estimates
