"""
Boxing AI - Step 3: Data preprocessing

This script prepares the data for Machine Learning:
1. remove the duplicate rows
2. cut each recording into windows of 0.8 seconds
3. calculate simple features for each window
4. remove the calm windows (no punch inside)
5. split into training, validation and test sets, in time order
6. save the three sets in data/processed

The raw CSV files are only read, never modified.

How to run it, from the project folder:
    poetry run preprocess
"""

import pandas as pd    # tables

from config import (CALM_WINDOW_LIMIT, PROCESSED_FOLDER, PUNCH_NAMES,
                    SENSOR_COLUMNS, TRAIN_PART, VALIDATION_PART, WINDOW_SIZE)
from data_loader import load_data
from data_statistics import add_total_columns
from features import calculate_features
from visualization import plot_window_strength, set_graph_style


def remove_duplicates(data):
    """Remove rows with the same 6 sensor values and the same punch type."""
    clean_data = data.drop_duplicates(subset=SENSOR_COLUMNS + ["punch"])
    print("Duplicate rows removed:", len(data) - len(clean_data))
    return clean_data


def make_windows(data):
    """Cut each recording into windows. One window becomes one row."""
    rows = []
    for name in PUNCH_NAMES:
        recording = data[data["punch"] == name]
        number_of_windows = len(recording) // WINDOW_SIZE   # // = whole number

        for i in range(number_of_windows):
            start = i * WINDOW_SIZE
            window = recording.iloc[start:start + WINDOW_SIZE]

            row = calculate_features(window)
            row["max_rotation"] = window["gyro_total"].max()  # to find calm windows
            row["start_s"] = window["time_s"].iloc[0]         # to check the split
            row["punch"] = name                               # the target
            rows.append(row)

    windows = pd.DataFrame(rows)
    print("Windows created:", len(windows))
    return windows


def remove_calm_windows(windows):
    """Keep only the windows with a fast movement inside."""
    is_punch = windows["max_rotation"] >= CALM_WINDOW_LIMIT
    print("Calm windows removed:", (~is_punch).sum())   # ~ means "not"
    print("Windows kept:", is_punch.sum())

    # max_rotation was only needed for this rule, it is not a feature
    return windows[is_punch].drop(columns="max_rotation")


def split_by_time(windows):
    """Use the start of each recording for training and the end for testing."""
    train_parts, validation_parts, test_parts = [], [], []

    for name in PUNCH_NAMES:
        recording = windows[windows["punch"] == name]   # already in time order
        train_end = int(len(recording) * TRAIN_PART)
        validation_end = int(len(recording) * (TRAIN_PART + VALIDATION_PART))

        train_parts.append(recording.iloc[:train_end])
        validation_parts.append(recording.iloc[train_end:validation_end])
        test_parts.append(recording.iloc[validation_end:])

    return {"train": pd.concat(train_parts),
            "validation": pd.concat(validation_parts),
            "test": pd.concat(test_parts)}


def show_split(sets):
    """Print the size of each set and the time range used for each punch."""
    counts = pd.DataFrame({name: table["punch"].value_counts()
                           for name, table in sets.items()})
    print("\nNumber of windows for each punch type:")
    print(counts)
    print("\nTotal:")
    print(counts.sum())

    print("\nTime range in each recording (seconds):")
    for set_name, table in sets.items():
        print(set_name)
        print(table.groupby("punch")["start_s"].agg(["min", "max"]).round(1))


def save_sets(sets):
    """Save each set as a CSV file in data/processed."""
    PROCESSED_FOLDER.mkdir(parents=True, exist_ok=True)   # create if missing
    for set_name, table in sets.items():
        table.to_csv(PROCESSED_FOLDER / f"{set_name}.csv", index=False)
        print("File saved:", f"{set_name}.csv", table.shape)


def main():
    """Run the preprocessing, one step after the other."""
    pd.set_option("display.width", 120)
    set_graph_style()

    data = load_data()
    data = remove_duplicates(data)
    data = add_total_columns(data)

    windows = make_windows(data)
    plot_window_strength(windows)
    windows = remove_calm_windows(windows)

    sets = split_by_time(windows)
    show_split(sets)
    save_sets(sets)


if __name__ == "__main__":
    main()
