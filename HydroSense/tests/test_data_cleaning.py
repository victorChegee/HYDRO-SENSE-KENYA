import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import pandas as pd, numpy as np
from src.data_cleaning import (impute_rainfall, cap_rainfall, fix_tank_level_outlier,
                                 fix_soil_moisture_outlier, flag_sensor_faults,
                                 report_missing, detect_outliers_iqr, impute_numeric_median)

def make_weather():
    return pd.DataFrame({"date": pd.date_range("2026-04-20", periods=5),
        "rainfall_mm": [1.6, np.nan, 5.0, 91.0, 0.0],
        "temperature_c": [20.4,19.8,20.6,20.2,20.8],
        "humidity_pct": [81.2,85.3,np.nan,81.2,77.4],
        "wind_speed_mps":[0.23,0.18,0.20,0.27,0.21],
        "solar_index":[0.376,0.376,0.358,0.352,0.377]})

def make_soil():
    return pd.DataFrame({"timestamp": pd.date_range("2026-04-20", periods=6, freq="D"),
        "zone_id": ["Zone_A","Zone_B","Zone_C","Zone_A","Zone_B","Zone_C"],
        "soil_moisture_pct":[33.0,30.0,28.0,31.0,8.5,27.0],
        "tank_level_liters":[4800,4700,9900,4600,4500,4400],
        "pump_flow_lpm":[18.0,22.0,0.0,17.0,20.0,25.0],
        "pump_power_watts":[437,461,490,444,445,492],
        "sensor_status":["OK","OK","CHECK","OK","OK","OK"]})

def test_impute_rainfall_no_na():
    assert impute_rainfall(make_weather())["rainfall_mm"].isna().sum() == 0

def test_impute_rainfall_zero():
    assert impute_rainfall(make_weather()).loc[1,"rainfall_mm"] == 0.0

def test_impute_humidity_median():
    df = impute_numeric_median(make_weather(), ["humidity_pct"])
    assert df["humidity_pct"].isna().sum() == 0

def test_cap_rainfall():
    df = cap_rainfall(make_weather(), high=80.0)
    assert df["rainfall_mm"].max() <= 80.0

def test_fix_tank():
    extra = pd.DataFrame({"timestamp":[pd.Timestamp("2026-04-19")],"zone_id":["Zone_C"],
        "soil_moisture_pct":[28.0],"tank_level_liters":[4800.0],
        "pump_flow_lpm":[25.0],"pump_power_watts":[490],"sensor_status":["OK"]})
    df2 = pd.concat([extra, make_soil()], ignore_index=True).sort_values("timestamp").reset_index(drop=True)
    df2 = fix_tank_level_outlier(df2, 6000.0)
    assert df2["tank_level_liters"].max() <= 6000.0
    assert df2["tank_level_liters"].isna().sum() == 0

def test_fix_soil_moisture():
    df = fix_soil_moisture_outlier(make_soil())
    assert df["soil_moisture_pct"].dropna().min() >= 20.0

def test_flag_faults():
    df = flag_sensor_faults(make_soil())
    assert "fault_flag" in df.columns and df.loc[2,"fault_flag"] == True

def test_detect_outliers():
    s = pd.Series([1,2,2,2,3,2,2,100])
    assert detect_outliers_iqr(s).iloc[-1] == True
