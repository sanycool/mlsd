"""One point-in-time assembly path for training and serving."""
import math
import pandas as pd

FEATURES = ["distance_km", "warehouse_load", "rain"]
SCHEMA_VERSION = "delivery-features-v1"


def timestamp(value):
    value = pd.Timestamp(value)
    if pd.isna(value) or value.tzinfo is None:
        raise ValueError("timestamp must be timezone aware")
    return value.tz_convert("UTC")


def assemble(order, events):
    as_of = timestamp(order["prediction_time"])
    if "event_time" in order and timestamp(order["event_time"]) >= as_of:
        raise ValueError("order event is not in the past")
    if "ingested_at" in order and timestamp(order["ingested_at"]) > as_of:
        raise ValueError("order has not arrived")
    known = [e for e in events if e["order_id"] == order["order_id"]
             and timestamp(e["event_time"]) < as_of and timestamp(e["ingested_at"]) <= as_of]
    # Idempotent event ingestion; a duplicate cannot change the selected state.
    known = {e["event_id"]: e for e in known}
    latest = max(known.values(), key=lambda e: (timestamp(e["event_time"]), e["event_id"]), default=None)
    raw_load = None if latest is None else latest.get("warehouse_load")
    try:
        load = None if raw_load is None else float(raw_load)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("invalid warehouse load") from exc
    if load is not None and (not math.isfinite(load) or not 0 <= load <= 1):
        raise ValueError("invalid warehouse load")
    return {"distance_km": float(order["distance_km"]), "warehouse_load": load, "rain": order["rain"]}


def event_index(events):
    result = {}
    records = events.to_dict("records") if isinstance(events, pd.DataFrame) else events
    for event in records:
        result.setdefault(event["order_id"], []).append(event)
    return result


def build_frame(orders, events):
    index = event_index(events)
    return pd.DataFrame([assemble(o, index.get(o["order_id"], []))
                         for o in orders.to_dict("records")], columns=FEATURES)


def mature_part(orders, period, cfg):
    start, end, snapshot = map(lambda x: pd.Timestamp(x, tz="UTC") if "T" not in x else timestamp(x), cfg["periods"][period])
    times = pd.to_datetime(orders["prediction_time"], utc=True)
    ready = pd.to_datetime(orders["label_ready_at"], utc=True)
    in_period = (times >= start) & (times < end)
    mask = in_period & (ready <= snapshot)
    audit = {"start_inclusive": start.isoformat(), "end_exclusive": end.isoformat(),
             "snapshot": snapshot.isoformat(), "total": int(in_period.sum()),
             "mature": int(mask.sum()), "excluded_immature": int((in_period & ~mask).sum())}
    return orders.loc[mask].reset_index(drop=True), audit
