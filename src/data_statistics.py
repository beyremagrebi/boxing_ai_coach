"""
Calculate and print numbers that describe the data.

This file is not called "statistics.py" because Python already has a built-in
module with that name, and Seaborn needs it.
"""

import numpy as np     # math on columns
import pandas as pd    # tables

from config import ACC_COLUMNS, CALM_LIMIT, GYRO_COLUMNS, SENSOR_COLUMNS


def show_structure(data):
    """Print the size, the types and simple statistics."""
    print("Rows and columns:", data.shape)
    print("\nFirst rows:")
    print(data.head())
    print("\nColumn types:")
    data.info()
    print("\nStatistics:")
    print(data[SENSOR_COLUMNS].describe().round(2))
    print("Observation: all sensor columns are numbers. The averages are close")
    print("to 0, but the minimum and maximum are far away. The gyroscope and")
    print("the accelerometer have very different scales (important for KNN).")


def add_total_columns(data):
    """Add the total strength of the movement = sqrt(x² + y² + z²)."""
    data["acc_total"] = np.sqrt((data[ACC_COLUMNS] ** 2).sum(axis=1))
    data["gyro_total"] = np.sqrt((data[GYRO_COLUMNS] ** 2).sum(axis=1))
    return data


def show_class_distribution(data):
    """Print the number and the percentage of rows for each punch type."""
    counts = data["punch"].value_counts()
    percent = (counts / len(data) * 100).round(1)
    print(pd.DataFrame({"rows": counts, "percent": percent}))


def show_strength(data):
    """Print the median and the maximum strength of each punch type."""
    totals = data.groupby("punch")[["acc_total", "gyro_total"]]
    print(totals.agg(["median", "max"]).round(2))
    print("Observation: the boxes overlap a lot, so one measurement cannot")
    print("identify a punch. Lead_hook has the lowest medians. Rear_jab (the")
    print("cross) reaches the highest maximum values.")


def show_calm_moments(data):
    """Print the percentage of calm rows for each punch type."""
    is_calm = data["gyro_total"] < CALM_LIMIT
    print("\nPercent of calm rows for each punch:")
    print((is_calm.groupby(data["punch"]).mean() * 100).round(1))
    print("Observation: about half of Lead_hook is calm.")


def show_correlation(data):
    """Print the correlation between the sensor columns."""
    print(data[SENSOR_COLUMNS].corr().round(2))


def show_summary():
    """Print what we found and what to consider in Step 3."""
    print("- Lead_hook has no header       -> already handled when loading")
    print("- 19 duplicate rows             -> remove them")
    print("- No missing values             -> no imputation needed")
    print("- Moderate class imbalance      -> use F1-score")
    print("- One row is only 5 ms          -> group rows into 0.8 s windows")
    print("- Calm moments between punches  -> decide what to do with them")
    print("- Extreme values look real      -> keep them")
    print("- Different scales (g, deg/s)   -> scale for KNN, on train only")
    print("- No boxer ID, sensor may move  -> split by blocks of time")
