"""
Settings of the project: folders, column names and limits.

If a path or a limit changes, we only need to edit this file.
"""

from pathlib import Path    # file and folder paths


# ---------- Folders ----------

PROJECT_FOLDER = Path(__file__).parent.parent   # the folder that contains src
DATA_FOLDER = PROJECT_FOLDER / "data" / "raw"
FIGURE_FOLDER = PROJECT_FOLDER / "outputs" / "figures"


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


# ---------- Graphs ----------

BLUE = "#257de0"         # main color of the graphs
