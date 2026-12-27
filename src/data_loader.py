"""
Read the raw CSV files.

The raw files are only read, never modified.
"""

import numpy as np     # math on columns
import pandas as pd    # tables

from config import DATA_FOLDER, PUNCH_NAMES, ROWS_PER_SECOND, SENSOR_COLUMNS


def show_first_lines():
    """Print the first line of each file to see if column names exist."""
    for name in PUNCH_NAMES:
        with open(DATA_FOLDER / f"{name}.csv", encoding="utf-8-sig") as file:
            print(name, "->", file.readline().strip())
    print("Observation: Lead_hook.csv has no column names. If we load it like")
    print("the others, its first measurement is used as names and is lost.")


def load_data():
    """Load the 6 files and join them into one table."""
    tables = []
    for name in PUNCH_NAMES:
        # Lead_hook has no header line, the other files have one (line 0)
        if name == "Lead_hook":
            header = None
        else:
            header = 0
        table = pd.read_csv(DATA_FOLDER / f"{name}.csv", header=header)

        table.columns = SENSOR_COLUMNS    # same short names everywhere
        table["time_s"] = np.arange(len(table)) / ROWS_PER_SECOND
        table["punch"] = name             # the label comes from the file name
        tables.append(table)

    return pd.concat(tables, ignore_index=True)
