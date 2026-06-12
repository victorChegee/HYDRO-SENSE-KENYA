# HydroSense-Kenya
### ICS 2207 Scientific Computing | Capstone Project

A scientific computing system for smart irrigation, water balance simulation,
and climate-aware decision support on a Kenyan demonstration farm.

---

## Project Overview

**Central Question:** Given weather and soil-sensor data, how can we model water
availability, estimate water deficit, simulate future soil moisture, and recommend
an efficient irrigation plan that minimises water use without exposing crops to
moisture stress?

**Dataset:** Real 15-minute sensor data from a Kenyan farm weather station, covering
2026-04-20 to 2026-05-20 (31 days, 2,943 readings), aggregated to daily values.

**Farm Zones:**
| Zone | Crop | Area | Min Moisture | Target | Field Capacity |
|------|------|------|-------------|--------|----------------|
| Zone_A | Tomato | 120 m² | 22% | 33% | 41% |
| Zone_B | Kale | 90 m² | 24% | 35% | 43% |
| Zone_C | Maize | 180 m² | 20% | 31% | 40% |

---

## Project Structure

```
HydroSense/
├── data/
│   ├── raw/
│   │   ├── weather_daily.csv            # 31-day daily weather (aggregated from sensor)
│   │   ├── soil_sensor_data.csv         # 3 zones × 30 days soil readings
│   │   ├── crop_zone_parameters.csv     # Crop thresholds and drainage coefficients
│   │   ├── weatherdata_raw_sensor.csv   # Original 15-min sensor file (2,943 rows)
│   │   └── weatherdata_column_notes.txt # Column descriptions and aggregation method
│   └── processed/
│       ├── cleaned_weather.csv          # Weather after imputation and outlier capping
│       ├── cleaned_soil.csv             # Soil data after cleaning and fault flagging
│       └── cleaned_irrigation_dataset.csv  # Full merged dataset (all sources joined)
│
├── notebooks/
│   ├── Level_1_Problem_Framing.ipynb
│   ├── Level_2_Vectorization_and_Error.ipynb
│   ├── Level_3_Numerical_Methods.ipynb
│   ├── Level_4_Data_Analysis_and_Visualization.ipynb
│   ├── Level_5_Simulation_and_Optimization.ipynb
│   └── Level_6_Final_Integration.ipynb
│
├── src/
│   ├── data_cleaning.py        # Loading, imputation, outlier detection, pipelines
│   ├── numerical_methods.py    # ET, water balance, root finding, FD, integration, Gauss
│   ├── simulation.py           # Euler, RK4, Monte Carlo
│   ├── optimization.py         # Greedy irrigation scheduler, multi-zone scheduling
│   └── visualization.py        # All figure functions (rainfall, soil, ET, MC, etc.)
│
├── tests/
│   ├── test_root_finding.py    # Bisection, Newton-Raphson, Secant tests
│   ├── test_integration.py     # Trapezoidal, Simpson's, finite difference tests
│   ├── test_linear_systems.py  # Gaussian elimination, 3-zone allocation tests
│   ├── test_simulation.py      # Euler, RK4, Monte Carlo tests
│   └── test_data_cleaning.py   # Imputation, capping, fault flagging, IQR tests
│
├── reports/
│   ├── final_scientific_report.pdf   # Full written scientific report
│   ├── HydroSense_Presentation.pptx  # 13-slide presentation deck
│   └── figures/                      # All generated figures (PNG)
│
├── AI_USE_LOG.md       # Documented AI use with prompts, modifications, validation
├── README.md           # This file
└── requirements.txt    # Pinned library versions
```

---

## Setup and Running

### Install dependencies
```bash
pip install -r requirements.txt
```

### Run the full pipeline
```bash
python run_hydrosense.py
```
Produces all cleaned datasets, figures, and simulation outputs.

### Run automated tests
```bash
python -m pytest tests/ -v
```
Expected: **39 tests passing**.

### Open notebooks
```bash
jupyter notebook notebooks/
```
Run Level_1 through Level_6 in order. Each notebook is self-contained.

---

## Core Mathematical Model

**Water balance:**
```
S(t+1) = S(t) + R(t) + I(t) − ET(t) − D(t)
D(t) = drainage_coeff × max(0, S(t) − field_capacity)
```

**Evapotranspiration (simplified empirical):**
```
ET = max(0, 0.12·T + 0.35·W + 2.4·Solar − 0.025·H)
```

---

## Six-Level Structure

| Level | Topic | Marks |
|-------|-------|-------|
| 1 | Problem framing, data dictionary, Python foundations | 10 |
| 2 | NumPy vectorization, floating point, error propagation | 15 |
| 3 | Root finding, finite differences, integration, linear systems | 20 |
| 4 | Pandas cleaning, statistical analysis, 6 visualisations | 15 |
| 5 | Euler/RK4 simulation, Monte Carlo (1,000 scenarios), optimisation | 25 |
| 6 | AI use log, testing, reproducibility, report, presentation | 15 |

---

## Key Results

| Metric | Value |
|--------|-------|
| Total rainfall (31 days) | 205.6 mm |
| Mean daily ET | 1.48 mm/day |
| Root-finding agreement (all 3 methods) | 6 decimal places |
| Newton-Raphson iterations | 2 |
| Bisection iterations | 26 |
| Monte Carlo scenarios | 1,000 (seed=42) |
| P(water shortage) | 0.0% |
| Water saving vs naive irrigation | 94% |
| Total tests passing | 39 / 39 |
| Data quality issues corrected | 7 |

---

## Assumptions and Limitations

1. Soil moisture is a lumped scalar per zone (no within-zone spatial gradients)
2. Daily timestep — sub-daily storm dynamics not captured
3. Simplified ET formula used (not full FAO Penman-Monteith)
4. No crop coefficients (Kc) applied — ET is uniform across crop types
5. Tank leakage and pipe losses ignored
6. 31-day observation window — no seasonal trend modelling
7. rg1tt sensor has a constant 0.2 mm/reading baseline offset (documented)

---

## Reproducibility

- Random seed fixed: `np.random.default_rng(42)` throughout
- Library versions pinned in `requirements.txt`
- MD5 checksums of all input files verified at runtime (Level 6 notebook)
- All figures regenerated deterministically on each pipeline run
