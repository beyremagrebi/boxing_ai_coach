"""
Boxing AI - Step 6: Optimization

Problem:    the models miss many Rear_hook windows. The sensor orientation
            is different in training and validation for this punch.
Hypothesis: features that describe the movement, without the orientation,
            will work better on new data.
Experiment: remove the orientation from the acceleration features.
            Everything else stays the same (models, settings, sets).

The two versions are compared on the validation set.
The test set is NOT used. We keep it for the final evaluation.

How to run it, from the project folder:
    poetry run optimize
"""

import pandas as pd    # tables
from sklearn.metrics import confusion_matrix, f1_score

from config import PUNCH_NAMES, RESULTS_FOLDER
from data_loader import load_set
from features import remove_orientation
from train import calculate_scores, create_models
from visualization import plot_before_after, set_graph_style

MODEL_NAMES = ["knn", "random_forest"]


def test_version(version, x_train, y_train, x_validation, y_validation):
    """Train the models with one version of the features."""
    scores = []         # one row for each model
    punch_scores = []   # one row for each model and punch

    for name in MODEL_NAMES:
        model = create_models()[name]    # same settings as in Step 4
        model.fit(x_train, y_train)

        train_accuracy, train_f1 = calculate_scores(model, x_train, y_train)
        validation_accuracy, validation_f1 = calculate_scores(
            model, x_validation, y_validation)
        scores.append({"model": name, "version": version,
                       "features": x_train.shape[1],
                       "train_accuracy": train_accuracy,
                       "validation_accuracy": validation_accuracy,
                       "train_f1": train_f1,
                       "validation_f1": validation_f1})

        predictions = model.predict(x_validation)
        # average=None gives one F1-score for each punch
        f1_by_punch = f1_score(y_validation, predictions,
                               labels=PUNCH_NAMES, average=None)
        for punch, f1 in zip(PUNCH_NAMES, f1_by_punch):
            punch_scores.append({"model": name, "version": version,
                                 "punch": punch, "f1": f1})

        print(f"\n{name}, {version} (rows = real, columns = predicted):")
        matrix = confusion_matrix(y_validation, predictions,
                                  labels=PUNCH_NAMES)
        print(pd.DataFrame(matrix, index=PUNCH_NAMES, columns=PUNCH_NAMES))

    return scores, punch_scores


def main():
    """Compare the models before and after the change."""
    pd.set_option("display.width", 120)
    pd.set_option("display.max_columns", None)
    set_graph_style()

    x_train, y_train = load_set("train")
    x_validation, y_validation = load_set("validation")

    before, before_punch = test_version(
        "before", x_train, y_train, x_validation, y_validation)
    after, after_punch = test_version(
        "after", remove_orientation(x_train), y_train,
        remove_orientation(x_validation), y_validation)

    scores = pd.DataFrame(before + after).round(3)
    scores = scores.sort_values("model", kind="stable")   # group by model
    print("\nScores before and after:")
    print(scores.to_string(index=False))
    scores.to_csv(RESULTS_FOLDER / "scores_optimization.csv", index=False)

    plot_before_after(pd.DataFrame(before_punch + after_punch))


if __name__ == "__main__":
    main()
