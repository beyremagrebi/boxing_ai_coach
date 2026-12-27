"""
Look for problems in the data: missing values, duplicates, impossible values.

These functions only report the problems. They do not fix them.
"""

from config import (ACC_COLUMNS, ACC_LIMIT, GYRO_COLUMNS, GYRO_LIMIT,
                    SENSOR_COLUMNS)


def check_missing_and_duplicates(data):
    """Look for missing values and duplicate rows."""
    print("Missing values:", data.isna().sum().sum())

    # A duplicate = the same 6 sensor values and the same punch type
    check_columns = SENSOR_COLUMNS + ["punch"]
    is_duplicate = data.duplicated(subset=check_columns)
    print("Duplicate rows:", is_duplicate.sum())
    print(data[is_duplicate]["punch"].value_counts())

    # keep=False shows the original rows and their copies
    all_copies = data[data.duplicated(subset=check_columns, keep=False)]
    print("\nExample of repeated rows in Lead_uppercut:")
    print(all_copies[all_copies["punch"] == "Lead_uppercut"].head(16))
    print("Observation: small blocks of rows appear twice. The sensor probably")
    print("sent some data two times. We will decide what to do in Step 3.")


def check_sensor_limits(data):
    """Compare the extreme values with the limits of the sensor."""
    acc = data[ACC_COLUMNS].abs()      # abs() removes the minus sign
    gyro = data[GYRO_COLUMNS].abs()
    almost_limit = ACC_LIMIT - 0.1     # 15.9 g

    print(f"Values above {ACC_LIMIT} g:", (acc > ACC_LIMIT).sum().sum())
    print(f"Values above {GYRO_LIMIT} deg/s:", (gyro > GYRO_LIMIT).sum().sum())
    print(f"Values touching the {ACC_LIMIT} g limit ({almost_limit} or more):",
          (acc >= almost_limit).sum().sum())
    print("Observation: no value is outside the sensor limits. The extreme")
    print("values are probably real punches, so deleting them would remove")
    print("useful information. 16 values touch the 16 g limit: the real")
    print("acceleration may have been higher.")
