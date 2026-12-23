import json
import pickle
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

from src.common import ROOT, digest, source_version, write_json
from src.features import FEATURES, SCHEMA_VERSION, build_frame, mature_part


def make_model(kind, seed=2026):
    prep = ColumnTransformer([
        ("numeric", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]),
         ["distance_km", "warehouse_load"]),
        ("rain", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["rain"]),
    ])
    model = {"constant": DummyRegressor(strategy="median"), "linear": LinearRegression(),
             "boosting": HistGradientBoostingRegressor(max_iter=100, max_leaf_nodes=15,
                 min_samples_leaf=40, early_stopping=False, random_state=seed)}[kind]
    return Pipeline([("prep", prep), ("model", model)])


def predict(model, x):
    with threadpool_limits(limits=1):
        return np.clip(model.predict(x[FEATURES]), 1, 168)


def fit_model(kind, x, y, seed=2026):
    model = make_model(kind, seed)
    with threadpool_limits(limits=1):
        model.fit(x[FEATURES], y)
    return model


def conformal_radius(y, p, alpha=0.1):
    residuals = np.abs(np.asarray(y) - np.asarray(p))
    k = min(len(residuals), int(np.ceil((len(residuals) + 1) * (1 - alpha))))
    return float(np.sort(residuals)[k - 1])


def export_linear(model, version, radius, fallback):
    prep = model.named_steps["prep"]
    num = prep.named_transformers_["numeric"]
    scale = num.named_steps["scale"]
    coef = model.named_steps["model"].coef_
    bias = float(model.named_steps["model"].intercept_ - np.dot(coef[:2], scale.mean_ / scale.scale_))
    return {"version": version, "data_version": "synthetic-seed-2026-v1", "schema_version": SCHEMA_VERSION,
            "features": FEATURES, "numeric_coef": (coef[:2] / scale.scale_).tolist(), "intercept": bias,
            "numeric_impute": num.named_steps["impute"].statistics_.tolist(),
            "rain_coef": dict(zip(prep.named_transformers_["rain"].categories_[0].tolist(), coef[2:].tolist())),
            "radius": radius, "fallback_hours": fallback, "source_version": source_version()}


def train(orders, events, cfg):
    parts, audits, matrices = {}, {}, {}
    for name in cfg["periods"]:
        parts[name], audits[name] = mature_part(orders, name, cfg)
        matrices[name] = build_frame(parts[name], events)
    # Group IDs never cross partitions; no group identifiers are model inputs.
    seen = set()
    for name, part in parts.items():
        users = set(part.user_id)
        if seen & users:
            raise ValueError(f"user overlap in {name}")
        seen |= users
    models, results = {}, []
    xtrain, xvalid = matrices["train"], matrices["valid"]
    for name in ["constant", "linear", "boosting"]:
        start = time.perf_counter()
        model = fit_model(name, xtrain, parts["train"].duration_hours, cfg["seed"])
        elapsed = time.perf_counter() - start
        p = predict(model, xvalid)
        # A fixed single-row check includes transformations, not HTTP/storage.
        for _ in range(5):
            predict(model, xvalid.iloc[:1])
        timings = []
        for _ in range(30):
            start = time.perf_counter()
            predict(model, xvalid.iloc[:1])
            timings.append((time.perf_counter() - start) * 1000)
        results.append({"model": name, "valid_mae_hours": float(np.mean(np.abs(p - parts["valid"].duration_hours))),
                        "predict_p95_ms": float(np.quantile(timings, .95)), "fit_seconds": elapsed,
                        "pickle_bytes": len(pickle.dumps(model, protocol=5))})
        models[name] = model
    best = min(r["valid_mae_hours"] for r in results)
    eligible = [r for r in results if r["valid_mae_hours"] <= best + cfg["selection_tolerance_hours"]
                and r["predict_p95_ms"] <= cfg["service"]["p95_budget_ms"]]
    if not eligible:
        raise RuntimeError("no candidate meets the predeclared validation rule")
    chosen = eligible[0]["model"]
    if chosen != "linear":
        raise RuntimeError("linear fusion optimization requires the linear candidate to pass selection")
    cal = parts["calibration"]
    radius = conformal_radius(cal.duration_hours, predict(models[chosen], matrices["calibration"]))
    fallback = float(np.median(parts["train"].duration_hours))
    bundle = export_linear(models[chosen], "delivery-v1", radius, fallback)
    artifact_dir = ROOT / "artifacts"
    artifact_dir.mkdir(exist_ok=True)
    joblib.dump({"pipeline": models[chosen], "radius": radius, "version": bundle["version"],
                 "schema_version": SCHEMA_VERSION}, artifact_dir / "pipeline.joblib")
    write_json(artifact_dir / "bundle-v1.json", bundle)
    v2 = dict(bundle, version="delivery-v2")
    write_json(artifact_dir / "bundle-v2.json", v2)
    write_json(artifact_dir / "active.json", {"bundle": "bundle-v1.json"})
    write_json(ROOT / "reports/splits.json", audits)
    write_json(ROOT / "reports/selection.json", {"rule": "first within 0.05h of best validation MAE and p95<=100ms",
               "chosen": chosen, "candidates": results, "conformal_radius_hours": radius,
               "calibration_n": len(cal), "test_used_for_selection": False})
    write_json(artifact_dir / "manifest.json", {"seed": cfg["seed"], "code_sha256": source_version(),
               "config_sha256": digest(ROOT / "configs/experiment.json"),
               "files": {p.name: digest(p) for p in artifact_dir.glob("*") if p.name != "manifest.json"},
               "data_checksums": json.loads((ROOT / "data/generated/checksums.json").read_text())})
    return models, chosen, bundle, parts, matrices
