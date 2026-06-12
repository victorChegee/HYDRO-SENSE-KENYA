"""
HydroSense-Kenya | src/data_cleaning.py
Data cleaning utilities for weather, soil sensor, and crop zone datasets.

Weather dataset origin (2026-04-20 to 2026-05-20, 31 days):
  Raw 15-min sensor file: weatherdata_raw_sensor.csv (2943 readings)
  Aggregation:
    rainfall_mm    = sum of positive rg1tt increments per day
    temperature_c  = temp_sht.mean()
    humidity_pct   = humidity_sht.mean()
    wind_speed_mps = wind_spd.mean()
    solar_index    = daytime si1145_vis.mean() / 1335 (capped 0-1)
  Data quality issues present:
    Row 7  (2026-04-27): rainfall_mm = 91.0 mm  [extreme storm, real event]
    Row 12 (2026-05-02): rainfall_mm = NA        [missing value]
    Row 19 (2026-05-09): humidity_pct = NA       [missing value]
"""

import pandas as pd
import numpy as np


def load_weather(path):
    df = pd.read_csv(path, na_values=["NA", ""])
    df["date"] = pd.to_datetime(df["date"])
    return df

def load_soil(path):
    df = pd.read_csv(path, na_values=["NA", ""])
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df

def load_params(path):
    return pd.read_csv(path, na_values=["NA", ""])

def load_raw_sensor(path):
    df = pd.read_csv(path)
    df["ts"] = pd.to_datetime(df["ts"], utc=True)
    return df

def aggregate_sensor_to_daily(df_raw):
    """Aggregate 15-min sensor readings to daily weather rows."""
    df_raw = df_raw.copy()
    df_raw["date"] = df_raw["ts"].dt.date
    rows = []
    for date, grp in df_raw.groupby("date"):
        grp = grp.sort_values("ts").reset_index(drop=True)
        diffs = grp["rg1tt"].diff().fillna(0)
        rainfall_mm = float(diffs[diffs > 0].sum())
        daytime = grp[grp["ts"].dt.hour.between(6, 18)]
        vis = float(daytime["si1145_vis"].mean()) if len(daytime) > 0 else float(grp["si1145_vis"].mean())
        rows.append({
            "date":           str(date),
            "rainfall_mm":    round(rainfall_mm, 1),
            "temperature_c":  round(float(grp["temp_sht"].mean()), 1),
            "humidity_pct":   round(float(grp["humidity_sht"].mean()), 1),
            "wind_speed_mps": round(float(grp["wind_spd"].mean()), 2),
            "solar_index":    round(min(vis / 1335.0, 1.0), 4),
        })
    result = pd.DataFrame(rows)
    result["date"] = pd.to_datetime(result["date"])
    return result

def report_missing(df, name="DataFrame"):
    counts = df.isna().sum()
    print(f"\n[Missing Values] {name}")
    print(counts[counts > 0].to_string() if counts.sum() > 0 else "  None found.")
    return counts

def impute_rainfall(df):
    """Fill NA rainfall with 0 (conservative: no record = no rain)."""
    df = df.copy()
    n = int(df["rainfall_mm"].isna().sum())
    df["rainfall_mm"] = df["rainfall_mm"].fillna(0.0)
    print(f"[Impute] rainfall_mm: {n} NA(s) -> 0.0 mm")
    return df

def impute_numeric_median(df, columns):
    """Replace NAs in listed columns with the column median."""
    df = df.copy()
    for col in columns:
        median_val = df[col].median()
        n = int(df[col].isna().sum())
        df[col] = df[col].fillna(median_val)
        if n:
            print(f"[Impute] {col}: {n} NA(s) -> median {median_val:.2f}")
    return df

def detect_outliers_iqr(series, k=1.5):
    """Return boolean mask of IQR-based outliers."""
    q1, q3 = series.quantile(0.25), series.quantile(0.75)
    iqr = q3 - q1
    return (series < q1 - k * iqr) | (series > q3 + k * iqr)

def cap_rainfall(df, high=80.0):
    """Cap extreme rainfall at high mm/day. 91mm on 2026-04-27 capped to 80mm."""
    df = df.copy()
    mask = df["rainfall_mm"] > high
    n = int(mask.sum())
    df.loc[mask, "rainfall_mm"] = high
    print(f"[Outlier] rainfall_mm: {n} value(s) capped at {high} mm")
    return df

def fix_tank_level_outlier(df, plausible_max=6000.0):
    """Replace tank spikes > plausible_max with NaN then forward/backward-fill."""
    df = df.copy()
    mask = df["tank_level_liters"] > plausible_max
    n = int(mask.sum())
    df.loc[mask, "tank_level_liters"] = np.nan
    df["tank_level_liters"] = df.groupby("zone_id")["tank_level_liters"].ffill().bfill()
    print(f"[Outlier] tank_level_liters: {n} spike(s) -> forward/backward-filled")
    return df

def fix_soil_moisture_outlier(df):
    """Replace soil_moisture_pct < 10% and NAs with zone median."""
    df = df.copy()
    for zone, group in df.groupby("zone_id"):
        valid = group["soil_moisture_pct"].dropna()
        valid = valid[valid >= 10.0]
        median_sm = valid.median() if len(valid) > 0 else group["soil_moisture_pct"].median()
        mask_low = (df["zone_id"] == zone) & (df["soil_moisture_pct"] < 10.0)
        mask_na  = (df["zone_id"] == zone) & df["soil_moisture_pct"].isna()
        n = int(mask_low.sum()) + int(mask_na.sum())
        df.loc[mask_low, "soil_moisture_pct"] = median_sm
        df.loc[mask_na,  "soil_moisture_pct"] = median_sm
        if n:
            print(f"[Outlier] soil_moisture_pct {zone}: {n} anomaly/NA -> {median_sm:.2f}%")
    return df

def flag_sensor_faults(df):
    """Flag rows where pump_flow_lpm == 0 or sensor_status != OK."""
    df = df.copy()
    df["fault_flag"] = (df["pump_flow_lpm"] == 0) | (df["sensor_status"] != "OK")
    print(f"[Flag] {int(df['fault_flag'].sum())} row(s) marked as sensor fault")
    return df

def clean_weather(df):
    """Full cleaning pipeline for weather_daily."""
    print("=== Cleaning: weather_daily ===")
    report_missing(df, "weather_daily (raw)")
    df = impute_rainfall(df)
    df = impute_numeric_median(df, ["humidity_pct"])
    df = cap_rainfall(df, high=80.0)
    print("Weather cleaning complete.\n")
    return df

def clean_soil(df):
    """Full cleaning pipeline for soil_sensor_data."""
    print("=== Cleaning: soil_sensor_data ===")
    report_missing(df, "soil_sensor_data (raw)")
    df = impute_numeric_median(df, ["soil_moisture_pct"])
    df = fix_tank_level_outlier(df)
    df = fix_soil_moisture_outlier(df)
    df = flag_sensor_faults(df)
    print("Soil cleaning complete.\n")
    return df

def descriptive_stats(df, label=""):
    numeric = df.select_dtypes(include=np.number)
    stats = numeric.describe().T
    stats["skew"] = numeric.skew()
    if label:
        print(f"\n[Stats] {label}")
        print(stats.to_string())
    return stats
