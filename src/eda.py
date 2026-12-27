"""
Boxing AI - Step 2: Exploratory Data Analysis (EDA)

Question: can we automatically identify boxing techniques
using sensor movement data?

- Task: supervised classification (each recording has a known punch type).
- Target: the column "punch" (6 classes).
- One raw row: one sensor measurement every 5 ms. It is NOT a full punch.
- Expected success: much better than always guessing the most common class.

Columns:
- gyro_x, gyro_y, gyro_z: how fast the wrist rotates (degrees per second)
- acc_x, acc_y, acc_z: acceleration of the wrist (g, 1 g = gravity)
- time_s: position in the file in seconds (for graphs, not for the model)
- punch: the punch type, taken from the file name

This is the main file: it runs every part of the analysis in order.
This script only looks at the data. It does not clean or change anything.
The results are printed in the terminal.
The graphs are saved in the folder outputs/figures.

Data source: S. Manoharan, "Boxing punch data", Zenodo, 2025 (CC BY 4.0)
https://doi.org/10.5281/zenodo.14965635

How to run it, from the project folder:
    poetry run python src/eda.py
"""

import pandas as pd    # tables

from data_loader import load_data, show_first_lines
from data_quality import check_missing_and_duplicates, check_sensor_limits
from data_statistics import (add_total_columns, show_calm_moments,
                             show_class_distribution, show_correlation,
                             show_strength, show_structure, show_summary)
from visualization import (plot_boxplots, plot_classes, plot_correlation,
                           plot_histograms, plot_orientation, plot_signal,
                           set_graph_style)


def print_title(title):
    """Print a visible title in the terminal."""
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)


def main():
    """Run the full analysis, one section after the other."""
    pd.set_option("display.width", 120)           # wider tables
    pd.set_option("display.max_columns", None)    # show all columns
    set_graph_style()

    print_title("1. First line of each file")
    show_first_lines()
    data = load_data()

    print_title("2. Structure of the data")
    show_structure(data)

    print_title("3. Missing values and duplicates")
    check_missing_and_duplicates(data)

    print_title("4. Class distribution")
    show_class_distribution(data)
    plot_classes(data)

    print_title("5. What does a punch look like?")
    plot_signal(data)

    print_title("6. Distribution of the sensor columns")
    plot_histograms(data)

    print_title("7. Strength of each punch type")
    data = add_total_columns(data)
    plot_boxplots(data)
    show_strength(data)

    print_title("8. Extreme values and calm moments")
    check_sensor_limits(data)
    show_calm_moments(data)

    print_title("9. Correlation")
    show_correlation(data)
    plot_correlation(data)

    print_title("10. Sensor orientation during each recording")
    plot_orientation(data)

    print_title("11. Summary: what we found -> what to consider in Step 3")
    show_summary()


if __name__ == "__main__":
    main()
