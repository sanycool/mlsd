"""One executed update; old final test is never used for this decision."""
import asyncio
import json

import joblib
import numpy as np
import pandas as pd

from src.benchmark import measure, request_from_order
from src.common import ROOT, digest, write_json
from src.evaluate import MANDATORY_SLICES, block_bootstrap, evaluate_slices, metrics
from src.service import Engine, FeatureStore, fused_predict
from src.replay import _replay
from src.train import conformal_radius, export_linear, fit_model, predict


def admission_gate(champion, candidate, interval, service, slices, cfg):
    rule = cfg["retrain"]
    by_name = {row.get("slice"): row for row in slices}
    slice_checks = {}
    for name in MANDATORY_SLICES:
        row = by_name.get(name, {})
        slice_checks[name] = (row.get("status") == "ok"
                             and row.get("n", 0) >= cfg["slices"]["minimum_n"]
                             and row.get("mae_hours", float("inf")) <= rule["max_mae_hours"]
                             and row.get("coverage_90", 0) >= rule["min_coverage"]
                             and row.get("mean_interval_width_hours", float("inf")) <= rule["max_interval_width_hours"])
    checks = {
        "mae_absolute": candidate["mae_hours"] <= rule["max_mae_hours"],
        "mae_vs_champion": candidate["mae_hours"] <= champion["mae_hours"] + rule["max_regression_hours"],
        "noninferiority_ci": interval["ci95"][0] >= -rule["max_regression_hours"],
        "coverage": candidate["coverage_90"] >= rule["min_coverage"],
        "interval_width": candidate["mean_interval_width_hours"] <= rule["max_interval_width_hours"],
        "service_p95": service["p95_ms"] <= cfg["service"]["p95_budget_ms"],
        "service_errors": service["errors"] == 0 and service["degraded"] == 0,
        "mandatory_slices": len(by_name) == len(slices) and all(slice_checks.values()),
    }
    return {"accepted": all(checks.values()), "checks": checks, "slice_checks": slice_checks}


def retrain(parts, matrices, events, champion_bundle, cfg):
    raw = parts["replay"]
    times = pd.to_datetime(raw.prediction_time, utc=True)
    ready = pd.to_datetime(raw.label_ready_at, utc=True)
    start = times.min().floor("D")
    train_end, cal_end, end = [start + pd.Timedelta(days=d) for d in (14, 21, 28)]
    train_mask = (times < train_end) & (ready <= train_end)
    cal_mask = (times >= train_end) & (times < cal_end) & (ready <= cal_end)
    test_mask = (times >= cal_end) & (times < end) & (ready <= end + pd.Timedelta(hours=169))
    x = matrices["replay"]
    model = fit_model("linear", x.loc[train_mask], raw.loc[train_mask, "duration_hours"], cfg["seed"])
    radius = conformal_radius(raw.loc[cal_mask, "duration_hours"], predict(model, x.loc[cal_mask]))
    candidate = export_linear(model, "delivery-v3-retrained", radius,
                              float(np.median(raw.loc[train_mask, "duration_hours"])))
    candidate["data_version"] = "replay-mature-update-1"
    part = raw.loc[test_mask].reset_index(drop=True)
    xtest = x.loc[test_mask].reset_index(drop=True)
    y = part.duration_hours.to_numpy()
    a = np.array([fused_predict(champion_bundle, r) for r in xtest.to_dict("records")])
    b = np.array([fused_predict(candidate, r) for r in xtest.to_dict("records")])
    champion_metrics, candidate_metrics = metrics(y, a, champion_bundle["radius"]), metrics(y, b, radius)
    interval = block_bootstrap(y, a, b, part.prediction_time, cfg["bootstrap_repeats"], cfg["seed"])
    records = [request_from_order(r) for r in part.to_dict("records")]
    engine = Engine(candidate, FeatureStore(events), timeout_ms=cfg["service"]["feature_timeout_ms"])
    service, raw_timings = measure(engine, records, cfg["benchmark"], cfg, "retrained_fused")
    pd.DataFrame(raw_timings).to_csv(ROOT / "reports/retrain_http_timings.csv", index=False)
    slices = evaluate_slices(y, b, xtest, radius, cfg)
    gate = admission_gate(champion_metrics, candidate_metrics, interval, service, slices, cfg)
    write_json(ROOT / "artifacts/bundle-retrained.json", candidate)
    joblib.dump({"pipeline": model, "radius": radius, "version": candidate["version"]}, ROOT / "artifacts/retrained.joblib")
    before = json.loads((ROOT / "artifacts/active.json").read_text())
    release_journal = []
    write_json(ROOT / "reports/retrain_release.json", release_journal)
    pd.DataFrame(columns=["request_id", "version"]).to_csv(ROOT / "reports/retrain_release_requests.csv", index=False)
    if gate["accepted"]:
        write_json(ROOT / "artifacts/approved-update.json", {"bundle": "bundle-retrained.json", "next_step": "shadow_then_canary"})
        release_journal, release_requests = asyncio.run(_replay(parts, events, champion_bundle, cfg, False,
                                                              candidate, "bundle-retrained.json"))
        pd.DataFrame(release_requests).to_csv(ROOT / "reports/retrain_release_requests.csv", index=False)
        write_json(ROOT / "reports/retrain_release.json", release_journal)
    else:
        write_json(ROOT / "artifacts/approved-update.json", {"bundle": None, "next_step": "keep_champion"})
    after = json.loads((ROOT / "artifacts/active.json").read_text())
    evidence = part[["order_id", "prediction_time", "duration_hours"]].copy()
    evidence["champion"] = a
    evidence["candidate"] = b
    evidence.to_csv(ROOT / "reports/retrain_predictions.csv", index=False)
    report = {"schedule": "weekly or confirmed mature MAE>3.2h; PSI alone requests investigation",
              "owner": "author of the lab acting as ML engineer; local simulation gate",
              "train": {"start": start.isoformat(), "end": train_end.isoformat(), "snapshot": train_end.isoformat(),
                        "n": int(train_mask.sum()), "excluded_immature": int(((times < train_end) & ~train_mask).sum())},
              "calibration": {"start": train_end.isoformat(), "end": cal_end.isoformat(), "snapshot": cal_end.isoformat(),
                              "n": int(cal_mask.sum()), "excluded_immature": int(((times >= train_end) & (times < cal_end) & ~cal_mask).sum())},
              "holdout": {"start": cal_end.isoformat(), "end": end.isoformat(), "snapshot": (end + pd.Timedelta(hours=169)).isoformat(), "n": int(test_mask.sum())},
              "champion": champion_metrics, "candidate": candidate_metrics, "interval": interval,
              "mandatory_slices": slices, "service": service, "decision": gate,
              "active_before": before, "active_after": after,
              "old_final_test_reused": False, "action": "released_after_shadow_canary" if gate["accepted"] and release_journal[-1]["event"] == "promoted" else "keep_champion",
              "rollback": "restore artifacts/active.json to bundle-v1.json; whole compatible bundle"}
    write_json(ROOT / "reports/retraining.json", report)
    return report
