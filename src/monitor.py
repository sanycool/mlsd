"""Immediate distribution checks and delayed, prediction-time cohort quality."""
import numpy as np
import pandas as pd

from src.common import ROOT, write_json
from src.features import build_frame
from src.service import fused_predict


def psi(reference, current):
    edges = np.r_[-np.inf, np.unique(np.quantile(reference, np.arange(1, 10) / 10)), np.inf]
    p, q = np.histogram(reference, edges)[0] + .5, np.histogram(current, edges)[0] + .5
    p, q = p / p.sum(), q / q.sum()
    return float(np.sum((q - p) * np.log(q / p)))


def closed_cohort(part, as_of, delay_hours=169):
    times = pd.to_datetime(part.prediction_time, utc=True)
    ready = pd.to_datetime(part.label_ready_at, utc=True)
    deadline = times.dt.floor("D") + pd.Timedelta(days=1, hours=delay_hours)
    closed = deadline <= pd.Timestamp(as_of)
    arrived = ready <= pd.Timestamp(as_of)
    usable = closed & arrived
    return usable, {"total": len(part), "ready_labels": int(arrived.sum()),
                    "ready_fraction": float(arrived.mean()), "closed_cohort_rows": int(usable.sum()),
                    "immature_or_open_rows": int((~usable).sum())}


def monitor(parts, matrices, events, bundle, cfg):
    part = parts["replay"]
    x = matrices["replay"]
    p = np.array([fused_predict(bundle, r) for r in x.to_dict("records")])
    times = pd.to_datetime(part.prediction_time, utc=True)
    reference = matrices["train"].distance_km.to_numpy()
    rows = []
    for day in sorted(times.dt.floor("D").unique()):
        mask = times.dt.floor("D") == day
        current = part.loc[mask]
        after_day = day + pd.Timedelta(days=1)
        dist = psi(reference, x.loc[mask, "distance_km"])
        mask_early, early = closed_cohort(current, after_day, cfg["monitor"]["cohort_delay_hours"])
        mask_late, late = closed_cohort(current, after_day + pd.Timedelta(hours=169), cfg["monitor"]["cohort_delay_hours"])
        y = current.duration_hours.to_numpy()
        pred = p[np.asarray(mask)]
        mae = float(np.mean(abs(y[np.asarray(mask_late)] - pred[np.asarray(mask_late)]))) if mask_late.any() else None
        rows.append({"day": day.isoformat(), "n": int(mask.sum()), "distance_psi": dist,
                     "drift_alarm": dist > cfg["monitor"]["psi_limit"],
                     "early_ready_fraction": early["ready_fraction"], "early_quality_rows": early["closed_cohort_rows"],
                     "late_ready_fraction": late["ready_fraction"], "late_quality_rows": late["closed_cohort_rows"],
                     "mature_mae_hours": mae, "quality_alarm": mae is not None and mae > cfg["monitor"]["mae_limit_hours"],
                     "action": "validate_contract_then_wait_for_mature_quality" if dist > cfg["monitor"]["psi_limit"] else "observe"})
    pd.DataFrame(rows).to_csv(ROOT / "reports/cohort_monitoring.csv", index=False)
    first = next((r for r in rows if r["drift_alarm"]), None)
    result = {"distribution_incident": {"injected": "replay day 8: distance U(0,1000) -> U(700,1000)",
                "first_alarm": first, "observations_to_detect": first["n"] if first else None,
                "mature_quality_alarms": sum(r["quality_alarm"] for r in rows),
                "interpretation": "Composition drift is not evidence of conditional quality deterioration; contract checked separately."},
              "cohort_policy": "UTC prediction day closes at day end + 168h + 1h; no immature targets treated as zero"}
    write_json(ROOT / "reports/monitoring.json", result)
    return result
