"""Audited survival metrics and validation-only calibration utilities.

The study endpoint and splits are inputs to this module; nothing here changes them.
IBS uses training-set censoring (IPCW) on one prespecified grid shared by models.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp
from sksurv.metrics import concordance_index_censored, integrated_brier_score
from sksurv.util import Surv
from pycox.evaluation import EvalSurv


DEFAULT_TIME_GRID = np.arange(1.0, 96.0, 1.0)


def _step_survival(surv: pd.DataFrame, grid: np.ndarray) -> pd.DataFrame:
    """Right-continuous step interpolation, with S(0)=1 and flat tail."""
    frame = surv.copy()
    frame.index = frame.index.astype(float)
    frame = frame.sort_index()
    validate_survival(frame)
    if frame.index.has_duplicates:
        frame = frame.groupby(level=0).last()
    origin = pd.DataFrame(np.ones((1, frame.shape[1])), index=[0.0], columns=frame.columns)
    frame = pd.concat([origin, frame]).groupby(level=0).last().sort_index()
    union = np.unique(np.r_[frame.index.values, grid])
    return frame.reindex(union).ffill().loc[grid].clip(0.0, 1.0)


def validate_survival(surv: pd.DataFrame) -> None:
    values = surv.to_numpy(float)
    times = surv.index.to_numpy(float)
    if not len(times) or not values.shape[1] or not np.isfinite(times).all() or (times < 0).any() or (np.diff(times) <= 0).any():
        raise ValueError('Survival times must be finite, nonnegative, unique and increasing')
    if not np.isfinite(values).all():
        raise ValueError("Survival probabilities contain non-finite values")
    if (values < -1e-10).any() or (values > 1 + 1e-10).any():
        raise ValueError("Survival probabilities fall outside [0, 1]")
    if (np.diff(values, axis=0) > 1e-8).any():
        raise ValueError("Survival probabilities must be non-increasing in time")


def _outcomes(times, events):
    t, e = np.asarray(times, float), np.asarray(events)
    if t.ndim != 1 or e.ndim != 1 or not len(t) or len(t) != len(e):
        raise ValueError('Outcomes must be equal-length nonempty vectors')
    if not np.isfinite(t).all() or (t < 0).any() or not np.isin(e, [0, 1]).all():
        raise ValueError('Require finite nonnegative times and binary event indicators')
    return t, e.astype(bool)


def evaluate_survival(train_times, train_events, target_times, target_events,
                      risks, surv: pd.DataFrame, grid=DEFAULT_TIME_GRID):
    grid = np.asarray(grid, float)
    train_times, train_events = _outcomes(train_times, train_events)
    target_times, target_events = _outcomes(target_times, target_events)
    risks = np.asarray(risks, float)
    if risks.ndim != 1 or len(risks) != len(target_times) or not np.isfinite(risks).all():
        raise ValueError('Require one finite risk score per target observation')
    surv = surv.copy()
    surv.index = surv.index.astype(float)
    surv = surv.sort_index()
    # Reject malformed predictions before interpolation can clip away errors.
    validate_survival(surv.sort_index())
    if surv.shape[1] != len(target_times):
        raise ValueError('Survival columns must match target observations in order')
    # Use a fixed prespecified grid; never silently change the estimand by split.
    # sksurv requires evaluation times inside both observed follow-up ranges.
    lower = float(np.min(target_times))
    upper = min(float(np.max(train_times)), float(np.max(target_times)))
    if grid.ndim != 1 or len(grid) < 2 or not np.isfinite(grid).all() or np.any(np.diff(grid) <= 0):
        raise ValueError("IBS grid must be strictly increasing with >=2 points")
    if grid[0] < lower or grid[-1] >= upper:
        raise ValueError(f"Prespecified IBS grid [{grid[0]}, {grid[-1]}] unsupported by follow-up [{lower}, {upper}); choose and document a common supported grid before experiments")
    use_grid = grid
    if len(use_grid) < 2:
        raise ValueError("Fewer than two admissible IBS time points")
    surv_grid = _step_survival(surv, use_grid)
    validate_survival(surv_grid)
    y_train = Surv.from_arrays(np.asarray(train_events, bool), np.asarray(train_times, float))
    y_target = Surv.from_arrays(np.asarray(target_events, bool), np.asarray(target_times, float))
    ibs = integrated_brier_score(y_train, y_target, surv_grid.T.to_numpy(), use_grid)
    ev = EvalSurv(_step_survival(surv, np.unique(np.r_[surv.index.to_numpy(float), np.asarray(target_times, float)])), np.asarray(target_times, float),
                  np.asarray(target_events, int), censor_surv="km")
    ctd = ev.concordance_td("antolini")
    concordance = concordance_index_censored(np.asarray(target_events, bool),
                                         np.asarray(target_times, float),
                                         np.asarray(risks, float))
    return {"cindex": float(concordance[0]), "ctd": float(ctd), "ibs": float(ibs),
            "concordant_pairs": int(concordance[1]), "discordant_pairs": int(concordance[2]),
            "tied_risk_pairs": int(concordance[3]), "tied_time_pairs": int(concordance[4]),
            "grid_start": float(use_grid[0]), "grid_end": float(use_grid[-1]),
            "grid_n": int(len(use_grid))}


def apply_hazard_scale(surv: pd.DataFrame, gamma: float) -> pd.DataFrame:
    # S=exp(-H); multiplying H by gamma is equivalent to S**gamma.
    if not np.isfinite(gamma) or gamma <= 0:
        raise ValueError('Hazard scale must be finite and positive')
    validate_survival(surv)
    return surv.pow(float(gamma))


def fit_validation_calibrator(train_times, train_events, val_times, val_events,
                              risks, val_surv, grid=DEFAULT_TIME_GRID):
    baseline = evaluate_survival(train_times, train_events, val_times, val_events, risks, val_surv, grid)
    y_train = Surv.from_arrays(np.asarray(train_events, bool), np.asarray(train_times, float))
    y_val = Surv.from_arrays(np.asarray(val_events, bool), np.asarray(val_times, float))
    probabilities = _step_survival(val_surv, np.asarray(grid, float)).T.to_numpy()
    def objective(log_gamma):
        # Rank metrics are unnecessary inside the scalar calibration optimizer.
        return integrated_brier_score(y_train, y_val, probabilities ** np.exp(log_gamma), grid)
    result = minimize_scalar(objective, bounds=(-3.0, 3.0), method="bounded",
                             options={"xatol": 1e-5})
    if not result.success:
        raise RuntimeError(f"Validation calibration failed: {result.message}")
    use_fitted = np.isfinite(result.fun) and result.fun < baseline['ibs']
    return {"gamma": float(np.exp(result.x)) if use_fitted else 1.0,
            "validation_ibs": float(result.fun) if use_fitted else baseline['ibs'],
            "method": "validation cumulative-hazard scaling"}


def breslow_survival(train_times, train_events, train_log_risks, target_log_risks):
    """Breslow Cox baseline fitted ONLY on training predictions/outcomes.

    Uses log-risk stabilization and event-time ties (Breslow approximation).
    Returns an event-time indexed survival DataFrame for validation subjects.
    """
    t, e = _outcomes(train_times, train_events)
    r = np.asarray(train_log_risks, dtype=float)
    target = np.asarray(target_log_risks, dtype=float)
    if r.ndim != 1 or target.ndim != 1 or not len(target) or len(t) != len(r) or not np.isfinite(np.r_[t, r, target]).all():
        raise ValueError("Invalid Cox training/validation inputs")
    event_times, counts = np.unique(t[e], return_counts=True)
    if not len(event_times):
        raise ValueError("Cannot estimate Cox baseline without training events")
    log_increments = []
    for et, d in zip(event_times, counts):
        log_increments.append(np.log(d) - logsumexp(r[t >= et]))
    log_h0 = np.logaddexp.accumulate(log_increments)
    # Compute H0(t)*exp(r) before exponentiating; no clipped risks or S0 powers.
    with np.errstate(over='ignore', under='ignore'):
        survival = np.exp(-np.exp(log_h0[:, None] + target[None, :]))
    return pd.DataFrame(survival, index=event_times)
