"""
Settings of the project: folders, column names and limits.

If a path or a limit changes, we only need to edit this file.
"""

from pathlib import Path    # file and folder paths


# ---------- Folders ----------

PROJECT_FOLDER = Path(__file__).parent.parent   # the folder that contains src
DATA_FOLDER = PROJECT_FOLDER / "data" / "raw"
PROCESSED_FOLDER = PROJECT_FOLDER / "data" / "processed"
FIGURE_FOLDER = PROJECT_FOLDER / "outputs" / "figures"
RESULTS_FOLDER = PROJECT_FOLDER / "outputs" / "results"
MODEL_FOLDER = PROJECT_FOLDER / "models"


# ---------- Data ----------

PUNCH_NAMES = ["Lead_jab", "Lead_hook", "Lead_uppercut",
               "Rear_jab", "Rear_hook", "Rear_uppercut"]

GYRO_COLUMNS = ["gyro_x", "gyro_y", "gyro_z"]   # rotation speed (deg/s)
ACC_COLUMNS = ["acc_x", "acc_y", "acc_z"]       # acceleration (g)
SENSOR_COLUMNS = GYRO_COLUMNS + ACC_COLUMNS

ROWS_PER_SECOND = 200    # one row every 5 ms


# ---------- Limits ----------

ACC_LIMIT = 16           # sensor limit in g (given in the paper)
GYRO_LIMIT = 2000        # sensor limit in deg/s (given in the paper)
CALM_LIMIT = 50          # below 50 deg/s we say "calm" (our own simple choice)


# ---------- Preprocessing ----------

WINDOW_SIZE = 160        # 160 rows = 0.8 seconds (length used in the paper)
CALM_WINDOW_LIMIT = 300  # a window that never reaches 300 deg/s has no punch
TRAIN_PART = 0.70        # first 70% of each recording
VALIDATION_PART = 0.15   # next 15% (the last 15% is the test set)


# ---------- Models ----------

RANDOM_STATE = 42        # fixed number, so we get the same results every time


# ---------- Graphs ----------

BLUE = "#257de0"         # main color of the graphs
ORANGE = "#f47230"       # second color, to compare two things
