"""Open-Meteo daily weather (6am–7pm weekdays) → merge with R2 history → CSV + Parquet.

Idempotent: one row per Date; repeat runs same day overwrite via drop_duplicates(keep=last).
"""

from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path

import pandas as pd
import requests

from weather_r2 import (
    configure_logging,
    data_dir,
    discord_user_prefix,
    download_object_if_exists,
    env_float_required,
    env_int,
    env_required,
    fold_upload_results,
    parquet_basename_from_csv_key,
    r2_object_key,
    r2_prefix,
    s3_client,
    send_discord_alert,
    upload_file_if_changed,
)

logger = logging.getLogger("weather.daily")

OPEN_METEO_URL = "https://api.open-meteo.com/v1/forecast"

DAILY_CSV_KEY = env_required("R2_WEATHER_DAILY_CSV_KEY")

TIMEZONE = env_required("TIMEZONE")
PAST_DAYS = env_int("WEATHER_PAST_DAYS", 5)
START_HOUR = env_int("WEATHER_START_HOUR", 6)
END_HOUR = env_int("WEATHER_END_HOUR", 19)

# WMO weather_code → severity (higher = worse commute)
WMO_SEVERITY: dict[int, int] = {
    99: 100,
    96: 95,
    75: 90,
    73: 85,
    71: 80,
    86: 78,
    85: 75,
    95: 70,
    65: 68,
    82: 65,
    63: 60,
    81: 58,
    61: 55,
    80: 52,
    55: 50,
    53: 45,
    51: 40,
    48: 30,
    45: 25,
    3: 20,
    2: 10,
    1: 5,
    0: 0,
}

# km/h thresholds → severity when wind dominates over WMO code
WIND_SEVERITY_STEPS: tuple[tuple[float, int], ...] = (
    (50.0, 48),
    (40.0, 42),
    (30.0, 35),
)

# Proxy WMO code when wind severity beats the hour's weather code (partly cloudy)
WIND_PROXY_WMO = 2

WEATHER_COLUMNS = [
    "Date",
    "AvgTemp",
    "MedianTemp",
    "MinTemp",
    "MaxTemp",
    "MinHumidity",
    "MaxHumidity",
    "MaxWindKmh",
    "WorstCoco",
    "WAH",
    "Comment",
]


def wind_severity(kmh: float) -> int:
    if pd.isna(kmh):
        return 0
    for threshold, sev in WIND_SEVERITY_STEPS:
        if kmh >= threshold:
            return sev
    return 0


def normalize_dates(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, errors="coerce").dt.strftime("%Y-%m-%d")


def worst_commute_condition(group: pd.DataFrame):
    """Worst hour by max(WMO severity, wind severity); wind-only uses WIND_PROXY_WMO."""
    best_sev = -1
    best_coco: int | None = None
    for _, row in group.iterrows():
        coco = row.get("coco")
        if pd.isna(coco):
            continue
        code = int(coco)
        wmo_s = WMO_SEVERITY.get(code, 0)
        w_s = wind_severity(float(row.get("wind", 0) or 0))
        eff = max(wmo_s, w_s)
        if eff > best_sev:
            best_sev = eff
            best_coco = code if wmo_s >= w_s else WIND_PROXY_WMO
    if best_coco is None:
        return pd.NA
    return best_coco


def load_skip_dates(client, bucket: str, prefix: str) -> set[str]:
    key_name = (os.getenv("R2_SKIP_DATES_KEY") or "").strip()
    if not key_name:
        return set()
    base = data_dir()
    local = base / key_name
    r2_key = r2_object_key(prefix, key_name)
    if not download_object_if_exists(client, bucket, r2_key, local):
        return set()
    try:
        raw = json.loads(local.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        logger.warning("Could not parse skip dates JSON (%s).", type(e).__name__)
        return set()
    if isinstance(raw, list):
        return {str(d).strip() for d in raw if d}
    logger.warning("skip_dates.json must be a JSON array of date strings.")
    return set()


def load_existing_history(csv_path: Path, pq_path: Path) -> pd.DataFrame:
    """Load prior table from local paths (filled from R2 before merge)."""
    csv_p = csv_path
    pq_p = pq_path
    if csv_p.is_file():
        try:
            df = pd.read_csv(csv_p)
            logger.info("Loaded %d rows from existing CSV.", len(df))
            return df
        except Exception:
            logger.warning("Failed to read existing CSV; trying parquet.")
    if pq_p.is_file():
        try:
            df = pd.read_parquet(pq_p)
            logger.info("Loaded %d rows from existing parquet.", len(df))
            return df
        except Exception:
            logger.warning("Failed to read existing parquet.")
    logger.info("No existing history; starting fresh.")
    return pd.DataFrame(columns=WEATHER_COLUMNS)


def commute_coordinates() -> tuple[float, float, float, float]:
    """Home and work lat/lon from env (sensitive — never log values)."""
    return (
        env_float_required("HOME_LATITUDE"),
        env_float_required("HOME_LONGITUDE"),
        env_float_required("WORK_LATITUDE"),
        env_float_required("WORK_LONGITUDE"),
    )


def fetch_open_meteo_hourly(latitude: float, longitude: float, site: str) -> pd.DataFrame:
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "hourly": [
            "temperature_2m",
            "relative_humidity_2m",
            "weather_code",
            "wind_speed_10m",
        ],
        "timezone": TIMEZONE,
        "past_days": PAST_DAYS,
        "forecast_days": 1,
    }
    resp = requests.get(OPEN_METEO_URL, params=params, timeout=(5, 60))
    resp.raise_for_status()
    payload = resp.json()
    hourly = payload.get("hourly") or {}
    df = pd.DataFrame(
        {
            "time": pd.to_datetime(hourly.get("time", [])),
            "temp": hourly.get("temperature_2m", []),
            "rhum": hourly.get("relative_humidity_2m", []),
            "coco": hourly.get("weather_code", []),
            "wind": hourly.get("wind_speed_10m", []),
        }
    )
    logger.info("Fetched %d hourly rows from Open-Meteo (%s).", len(df), site)
    return df


def fetch_commute_hourly() -> pd.DataFrame:
    """Home + work hourly series combined for commute-window aggregation."""
    h_lat, h_lon, w_lat, w_lon = commute_coordinates()
    home = fetch_open_meteo_hourly(h_lat, h_lon, "home")
    work = fetch_open_meteo_hourly(w_lat, w_lon, "work")
    if home.empty and work.empty:
        return home
    if home.empty:
        return work
    if work.empty:
        return home
    return pd.concat([home, work], ignore_index=True)


def aggregate_daily(df: pd.DataFrame, skip_dates: set[str]) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=WEATHER_COLUMNS)

    df = df[
        (df["time"].dt.hour >= START_HOUR) & (df["time"].dt.hour <= END_HOUR)
    ].copy()
    df = df[df["time"].dt.dayofweek < 5]
    df["Date"] = normalize_dates(df["time"])
    df["coco"] = pd.to_numeric(df["coco"], errors="coerce").astype("Int16")

    daily = df.groupby("Date", as_index=False).agg(
        AvgTemp=("temp", "mean"),
        MedianTemp=("temp", "median"),
        MinTemp=("temp", "min"),
        MaxTemp=("temp", "max"),
        MinHumidity=("rhum", "min"),
        MaxHumidity=("rhum", "max"),
        MaxWindKmh=("wind", "max"),
    )

    worst_rows = [
        {"Date": date, "WorstCoco": worst_commute_condition(grp)}
        for date, grp in df.groupby("Date")
    ]
    daily = daily.merge(pd.DataFrame(worst_rows), on="Date", how="left")

    for col in ("AvgTemp", "MedianTemp", "MinTemp", "MaxTemp"):
        daily[col] = daily[col].round(2)
    for col in ("MinHumidity", "MaxHumidity"):
        daily[col] = daily[col].round(0)
    daily["MaxWindKmh"] = daily["MaxWindKmh"].round(1)

    if skip_dates:
        before = len(daily)
        daily = daily[~daily["Date"].isin(skip_dates)]
        if before != len(daily):
            logger.info("Excluded %d skip date(s) from this fetch.", before - len(daily))

    daily["WAH"] = "F"
    daily["Comment"] = ""
    return daily


def merge_history(df_old: pd.DataFrame, df_daily: pd.DataFrame) -> pd.DataFrame:
    if not df_old.empty and "Date" in df_old.columns:
        df_old = df_old.copy()
        df_old["Date"] = normalize_dates(df_old["Date"])
    if not df_daily.empty and "Date" in df_daily.columns:
        df_daily = df_daily.copy()
        df_daily["Date"] = normalize_dates(df_daily["Date"])

    overrides: dict[str, dict[str, str]] = {}
    if not df_old.empty:
        for _, row in df_old.iterrows():
            d = str(row.get("Date", ""))
            if not d or d == "NaT":
                continue
            overrides[d] = {
                "WAH": str(row.get("WAH", "F") or "F"),
                "Comment": row.get("Comment", "") or "",
            }

    if df_old.empty:
        full = df_daily.copy()
    elif df_daily.empty:
        full = df_old.copy()
    else:
        full = pd.concat([df_old, df_daily], ignore_index=True)

    before = len(full)
    full = full.drop_duplicates(subset=["Date"], keep="last")
    if before != len(full):
        logger.info(
            "Deduped %d duplicate Date row(s); one row per calendar day.",
            before - len(full),
        )

    for idx, row in full.iterrows():
        d = str(row["Date"])
        if d not in overrides:
            continue
        if overrides[d]["WAH"] == "T":
            full.at[idx, "WAH"] = "T"
        c = overrides[d]["Comment"]
        if c and str(c).strip() and str(c) != "nan":
            full.at[idx, "Comment"] = c

    full["WAH"] = full["WAH"].fillna("F").astype(str)
    full["Comment"] = full["Comment"].fillna("").astype(str)

    ordered = [c for c in WEATHER_COLUMNS if c in full.columns]
    extra = [c for c in full.columns if c not in ordered]
    full = full[ordered + extra]
    return full.sort_values("Date").reset_index(drop=True)


def main() -> str:
    configure_logging()
    client, bucket = s3_client()
    prefix = r2_prefix()
    base = data_dir()

    csv_path = base / DAILY_CSV_KEY
    pq_name = parquet_basename_from_csv_key(DAILY_CSV_KEY)
    pq_path = base / pq_name
    key_csv = r2_object_key(prefix, DAILY_CSV_KEY)
    key_pq = r2_object_key(prefix, pq_name)

    download_object_if_exists(client, bucket, key_csv, csv_path)
    download_object_if_exists(client, bucket, key_pq, pq_path)

    skip_dates = load_skip_dates(client, bucket, prefix)
    logger.info("Skip dates loaded: %d", len(skip_dates))

    try:
        hourly = fetch_commute_hourly()
    except requests.RequestException as e:
        logger.error("Open-Meteo request failed (%s).", type(e).__name__)
        return "error"

    df_daily = aggregate_daily(hourly, skip_dates)
    df_old = load_existing_history(csv_path, pq_path)
    if "WAH" not in df_old.columns:
        df_old["WAH"] = "F"
    if "Comment" not in df_old.columns:
        df_old["Comment"] = ""

    full = merge_history(df_old, df_daily)
    logger.info("Saving %d day(s) (WAH=T: %d).", len(full), int((full["WAH"] == "T").sum()))

    full.to_csv(csv_path, index=False)
    full.to_parquet(pq_path, index=False)

    r_pq = upload_file_if_changed(
        client,
        bucket,
        key_pq,
        pq_path,
        content_type="application/vnd.apache.parquet",
        public=True,
    )
    r_csv = upload_file_if_changed(
        client,
        bucket,
        key_csv,
        csv_path,
        content_type="text/csv",
        public=True,
    )
    return fold_upload_results(r_pq, r_csv)


if __name__ == "__main__":
    ts = int(time.time())
    label = "Weather Daily"
    pre = discord_user_prefix()
    try:
        result = main()
        if result == "uploaded":
            send_discord_alert(f"✅ {label} — Uploaded to R2 at <t:{ts}:f>")
        elif result == "no-change":
            send_discord_alert(f"✅ {label} — No changes at <t:{ts}:f>")
        else:
            send_discord_alert(
                f"{pre}⚠️ {label} — Finished with status {result} at <t:{ts}:f>"
            )
    except Exception as e:
        logger.exception("Script failed.")
        send_discord_alert(f"{pre}❌ {label} failed at <t:{ts}:f>: {type(e).__name__}")
