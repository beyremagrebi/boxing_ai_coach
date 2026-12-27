"""
Draw the graphs and save them as images in outputs/figures.
"""

import matplotlib.pyplot as plt    # graphs
import seaborn as sns              # statistical graphs
from sklearn.metrics import confusion_matrix

from config import (BLUE, CALM_WINDOW_LIMIT, FIGURE_FOLDER, GYRO_COLUMNS,
                    ORANGE, PUNCH_NAMES, SENSOR_COLUMNS)


def set_graph_style():
    """Use the same simple style for all graphs."""
    sns.set_theme(style="whitegrid")


def save_figure(file_name):
    """Save the current graph as an image, then close it."""
    FIGURE_FOLDER.mkdir(parents=True, exist_ok=True)   # create if missing
    plt.tight_layout()
    plt.savefig(FIGURE_FOLDER / file_name, dpi=120)
    plt.close()
    print("Graph saved:", file_name)


def plot_classes(data):
    """Graph 1: number of rows for each punch type."""
    counts = data["punch"].value_counts()

    plt.figure(figsize=(8, 4))
    ax = sns.barplot(x=counts.values, y=counts.index, color=BLUE)
    ax.bar_label(ax.containers[0], fmt="{:,.0f}", padding=4)
    plt.title("Number of rows for each punch type")
    plt.xlabel("Number of rows")
    plt.ylabel("Punch type")
    plt.xlim(0, 85000)
    save_figure("1_class_distribution.png")
    print("Observation: Lead_hook has about twice as many rows as the smallest")
    print("class. Accuracy alone is not enough, so we will also use F1-score.")
    print("Always guessing Lead_hook would already be right for 27.4% of rows.")


def plot_signal(data):
    """Graph 2: 4 seconds of the Rear_jab recording."""
    example = data[(data["punch"] == "Rear_jab")
                   & (data["time_s"] >= 1) & (data["time_s"] < 5)]
    axis_colors = {"x": BLUE, "y": ORANGE, "z": "#00b894"}

    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    for axis_name, color in axis_colors.items():
        axes[0].plot(example["time_s"], example["acc_" + axis_name],
                     color=color, label=axis_name)
        axes[1].plot(example["time_s"], example["gyro_" + axis_name],
                     color=color, label=axis_name)

    axes[0].set_title("Rear_jab: acceleration during 4 seconds")
    axes[0].set_ylabel("Acceleration (g)")
    axes[1].set_title("Rear_jab: rotation speed during 4 seconds")
    axes[1].set_ylabel("Rotation (deg/s)")
    axes[1].set_xlabel("Time (seconds)")
    for ax in axes:
        ax.legend(title="Axis", loc="center left", bbox_to_anchor=(1, 0.5))
    save_figure("2_signal_example.png")
    print("Observation: the same pattern appears three times, probably three")
    print("punches with calm moments between them. The active part lasts a")
    print("little less than 1 second, so we need windows, not single rows.")
    print("The paper uses windows of 0.8 seconds (160 rows).")


def plot_histograms(data):
    """Graph 3: distribution of each sensor column."""
    fig, axes = plt.subplots(2, 3, figsize=(12, 6))
    for ax, column in zip(axes.flat, SENSOR_COLUMNS):
        ax.hist(data[column], bins=60, color=BLUE)
        ax.set_title(column)
        ax.set_xlabel("deg/s" if column in GYRO_COLUMNS else "g")
        ax.set_ylabel("Number of rows")
    plt.suptitle("Distribution of the six sensor columns")
    save_figure("3_histograms.png")
    print("Observation: most values are near 0 (calm moments). The long tails")
    print("are the fast movements, which describe the punches.")


def plot_boxplots(data):
    """Graph 4: strength of the movement for each punch type."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)

    sns.boxplot(data=data, x="acc_total", y="punch", color=BLUE,
                fliersize=1, ax=axes[0])
    axes[0].set_title("Total acceleration by punch type")
    axes[0].set_xlabel("Total acceleration (g)")
    axes[0].set_ylabel("Punch type")

    sns.boxplot(data=data, x="gyro_total", y="punch", color=BLUE,
                fliersize=1, ax=axes[1])
    axes[1].set_title("Total rotation speed by punch type")
    axes[1].set_xlabel("Total rotation speed (deg/s)")
    axes[1].set_ylabel("")
    save_figure("4_boxplots.png")


def plot_correlation(data):
    """Graph 5: correlation between the sensor columns."""
    correlation = data[SENSOR_COLUMNS].corr()

    plt.figure(figsize=(7, 5.5))
    sns.heatmap(correlation, annot=True, fmt=".2f",
                cmap="RdBu_r", vmin=-1, vmax=1)
    plt.title("Correlation between the six sensor columns")
    save_figure("5_correlation.png")
    print("Observation: all correlations are weak (-0.19 to 0.19). The columns")
    print("do not repeat each other, so we have a reason to keep all six.")


def plot_orientation(data):
    """Graph 6: does the sensor position change during a recording?"""
    block_start = (data["time_s"] // 10) * 10    # start of each 10 s block
    means = data.groupby(["punch", block_start])["acc_y"].mean().reset_index()

    fig, axes = plt.subplots(2, 3, figsize=(12, 6), sharey=True)
    for ax, name in zip(axes.flat, PUNCH_NAMES):
        one_punch = means[means["punch"] == name]
        ax.plot(one_punch["time_s"], one_punch["acc_y"],
                color=BLUE, linewidth=2)
        ax.axhline(0, color="gray", linewidth=1)
        ax.set_title(name)
        ax.set_xlabel("Time in the file (seconds)")
        ax.set_ylabel("Mean acc_y (g)")
    plt.suptitle("Average of acc_y every 10 seconds")
    save_figure("6_orientation.png")
    print("Observation: in Rear_hook the average jumps near 115 seconds. The")
    print("boxer or the sensor probably changed, but the files do not confirm")
    print("it. Lead_hook also changes strongly. The model could learn the")
    print("sensor position instead of the punch, so we must split carefully.")


def plot_window_strength(windows):
    """Graph 7: fastest rotation inside each window (used in Step 3)."""
    plt.figure(figsize=(9, 4.5))
    plt.hist(windows["max_rotation"], bins=range(0, 2150, 50), color=BLUE)
    plt.axvline(CALM_WINDOW_LIMIT, color="black", linestyle="--",
                label=f"Limit: {CALM_WINDOW_LIMIT} deg/s")
    plt.title("Fastest rotation inside each 0.8 s window")
    plt.xlabel("Maximum total rotation speed (deg/s)")
    plt.ylabel("Number of windows")
    plt.legend()
    save_figure("7_window_strength.png")
    print("Observation: there are two groups, calm windows on the left and")
    print("punches on the right. The limit is in the low area between them.")


def plot_train_validation(scores):
    """Graph 8: training and validation accuracy of each model."""
    # melt() puts the two accuracy columns one under the other for Seaborn
    long_table = scores.rename(columns={"train_accuracy": "training",
                                        "validation_accuracy": "validation"})
    long_table = long_table.melt(id_vars="model",
                                 value_vars=["training", "validation"],
                                 var_name="set", value_name="accuracy")

    plt.figure(figsize=(8, 4.5))
    ax = sns.barplot(data=long_table, x="model", y="accuracy", hue="set",
                     palette=[BLUE, ORANGE])
    for bars in ax.containers:
        ax.bar_label(bars, fmt="{:.2f}", padding=3)
    plt.title("Accuracy on training and validation data")
    plt.xlabel("Model")
    plt.ylabel("Accuracy")
    plt.ylim(0, 1.1)
    plt.legend(title="Data", loc="upper left", bbox_to_anchor=(1, 1))
    save_figure("8_train_validation.png")
    print("Observation: Random Forest is perfect on the training data but much")
    print("weaker on validation data. This gap is a sign of overfitting.")


def plot_confusion_matrices(y, all_predictions):
    """Graph 9: real punches (rows) and predicted punches (columns)."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=True)
    for ax, (name, predictions) in zip(axes, all_predictions.items()):
        matrix = confusion_matrix(y, predictions, labels=PUNCH_NAMES)
        sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues", cbar=False,
                    xticklabels=PUNCH_NAMES, yticklabels=PUNCH_NAMES, ax=ax)
        ax.set_title(name)
        ax.set_xlabel("Predicted punch")
        ax.tick_params(axis="x", rotation=45)
    axes[0].set_ylabel("Real punch")
    plt.suptitle("Confusion matrices on the validation set")
    save_figure("9_confusion_matrices.png")
    print("Observation: the diagonal shows the correct answers. Both models")
    print("recognize only 11 of the 29 Rear_hook windows. KNN often calls them")
    print("Lead_hook. Random Forest also misses most Lead_jab windows.")


def plot_before_after(punch_scores):
    """Graph 10: F1-score of each punch before and after the change."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), sharey=True)
    for ax, name in zip(axes, ["knn", "random_forest"]):
        one_model = punch_scores[punch_scores["model"] == name]
        sns.barplot(data=one_model, x="punch", y="f1", hue="version",
                    palette=[BLUE, ORANGE], ax=ax)
        for bars in ax.containers:
            ax.bar_label(bars, fmt="{:.2f}", padding=3, fontsize=9)
        ax.set_title(name)
        ax.set_xlabel("Punch type")
        ax.set_ylabel("F1-score")
        ax.set_ylim(0, 1.1)
        ax.tick_params(axis="x", rotation=30)
        ax.get_legend().remove()
    axes[1].legend(title="Version", loc="upper left", bbox_to_anchor=(1, 1))
    plt.suptitle("F1-score on validation, before and after the change")
    save_figure("10_before_after.png")
    print("Observation: both hooks improve, but Lead_jab becomes much worse.")
    print("The orientation caused errors, but it also gave useful information.")


def plot_final_confusion_matrix(y, predictions):
    """Graph 11: real and predicted punches on the test set."""
    matrix = confusion_matrix(y, predictions, labels=PUNCH_NAMES)

    plt.figure(figsize=(8, 6))
    ax = sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues", cbar=False,
                     xticklabels=PUNCH_NAMES, yticklabels=PUNCH_NAMES)
    ax.tick_params(axis="x", rotation=30)
    plt.title("Final model (KNN): confusion matrix on the test set")
    plt.xlabel("Predicted punch")
    plt.ylabel("Real punch")
    save_figure("11_final_confusion_matrix.png")
    print("Observation: uppercuts are recognized very well. Most mistakes mix")
    print("the two hands: Lead_jab with Rear_jab, and Rear_hook with Lead_hook.")
