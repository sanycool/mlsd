import numpy as np
import pandas as pd

from src.common import ROOT, write_json
from src.train import predict


MANDATORY_SLICES = ("distance>=700", "distance<700", "rain", "dry", "load>=0.8")


def slice_masks(x, cfg):
    return dict(zip(MANDATORY_SLICES, [
        x.distance_km >= cfg["slices"]["long_distance_km"],
        x.distance_km < cfg["slices"]["long_distance_km"],
        x.rain == "rain", x.rain == "dry",
        x.warehouse_load >= cfg["slices"]["high_load"],
    ]))


def evaluate_slices(y, p, x, radius, cfg, baseline=None):
    y, p = np.asarray(y), np.asarray(p)
    baseline = None if baseline is None else np.asarray(baseline)
    rows = []
    for name, mask in {"all": np.ones(len(x), bool), **slice_masks(x, cfg)}.items():
        mask = np.asarray(mask)
        n = int(mask.sum())
        row = {"slice": name, "n": n,
               "status": "ok" if n >= cfg["slices"]["minimum_n"] else "insufficient_data"}
        if row["status"] == "ok":
            row.update(metrics(y[mask], p[mask], radius))
            if baseline is not None:
                row["baseline_mae_hours"] = metrics(y[mask], baseline[mask])["mae_hours"]
        rows.append(row)
    return rows


def metrics(y, p, radius=None):
    y, p = np.asarray(y), np.asarray(p)
    under = np.maximum(y - p, 0)
    result = {"n": len(y), "positive_targets": int((y > 0).sum()),
              "underestimated_n": int((y > p).sum()), "mae_hours": float(np.mean(abs(y - p))),
              "underestimate_mean_all_hours": float(under.mean()),
              "underestimate_mean_conditional_hours": float(under[under > 0].mean()) if (under > 0).any() else 0,
              "underestimate_p95_hours": float(np.quantile(under, .95))}
    if radius is not None:
        lo, hi = np.maximum(1, p - radius), np.minimum(168, p + radius)
        result.update(coverage_90=float(np.mean((y >= lo) & (y <= hi))),
                      mean_interval_width_hours=float(np.mean(hi - lo)))
    return result


def block_bootstrap(y, a, b, times, repeats=1999, seed=2026):
    # Resample entire UTC calendar days, preserving paired losses and variable sizes.
    diff = np.abs(np.asarray(y) - a) - np.abs(np.asarray(y) - b)
    blocks = pd.to_datetime(times, utc=True).dt.floor("D")
    frame = pd.DataFrame({"block": blocks.to_numpy(), "diff": diff})
    grouped = frame.groupby("block").agg(total=("diff", "sum"), n=("diff", "size"))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(grouped), (repeats, len(grouped)))
    samples = grouped.total.to_numpy()[idx].sum(axis=1) / grouped.n.to_numpy()[idx].sum(axis=1)
    return {"baseline_minus_candidate_hours": float(diff.mean()),
            "ci95": np.quantile(samples, [.025, .975]).tolist(), "blocks": len(grouped),
            "unit": "UTC day", "repeats": repeats}


def evaluate(models, chosen, bundle, parts, matrices, cfg):
    part, x = parts["test"], matrices["test"]
    y = part.duration_hours.to_numpy()
    predictions = {name: predict(model, x) for name, model in models.items()}
    p = predictions[chosen]
    result = {"test": {name: metrics(y, pred, bundle["radius"] if name == chosen else None)
                       for name, pred in predictions.items()},
              "paired_block_bootstrap": block_bootstrap(y, predictions["constant"], p, part.prediction_time,
                                     cfg["bootstrap_repeats"], cfg["seed"]),
              "interval_method": "split conformal; separate mature calibration period; no test tuning"}
    slices = evaluate_slices(y, p, x, bundle["radius"], cfg, predictions["constant"])
    pd.DataFrame(slices).to_csv(ROOT / "reports/slices.csv", index=False)
    # Retain row-level evidence for every displayed metric.
    evidence = part[["order_id", "prediction_time", "duration_hours"]].copy()
    for name, values in predictions.items():
        evidence[f"prediction_{name}"] = values
    evidence["lower_90"] = np.maximum(1, p - bundle["radius"])
    evidence["upper_90"] = np.minimum(168, p + bundle["radius"])
    evidence.to_csv(ROOT / "reports/test_predictions.csv", index=False)
    write_json(ROOT / "reports/offline.json", result)
    return result
