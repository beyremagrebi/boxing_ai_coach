"""
Boxing AI - Step 5: Evaluation

This script studies the two models trained in Step 4:
1. compare the training and validation scores (overfitting?)
2. precision, recall and F1-score for each punch
3. confusion matrices: which punches are confused?
4. look for a reason: did the sensor orientation change?

The models are only evaluated here, they do not learn anything new.
The test set is NOT used. We keep it for the final evaluation.

How to run it, from the project folder:
    poetry run evaluate
"""

import joblib          # load a saved model
import pandas as pd    # tables
from sklearn.metrics import classification_report

from config import MODEL_FOLDER, RESULTS_FOLDER
from data_loader import load_set
from visualization import (plot_confusion_matrices, plot_train_validation,
                           set_graph_style)

MODEL_NAMES = ["knn", "random_forest"]


def show_overfitting():
    """Compare the training and validation scores saved in Step 4."""
    scores = pd.read_csv(RESULTS_FOLDER / "scores_before_optimization.csv")
    scores["gap"] = scores["train_accuracy"] - scores["validation_accuracy"]
    print("\nTraining and validation accuracy:")
    print(scores[["model", "train_accuracy", "validation_accuracy",
                  "gap"]].round(3))
    plot_train_validation(scores)


def show_report(model_name, y, predictions):
    """Print and save precision, recall and F1-score for each punch."""
    print(f"\nReport for {model_name} (validation set):")
    print(classification_report(y, predictions, digits=2))

    # output_dict=True gives the same numbers as a table that we can save
    report = classification_report(y, predictions, output_dict=True)
    table = pd.DataFrame(report).T.round(3)    # .T swaps rows and columns
    table.to_csv(RESULTS_FOLDER / f"validation_report_{model_name}.csv")


def show_orientation_change(x_train, y_train, x_validation, y_validation):
    """Compare the average acc_y of each punch in the two sets."""
    table = pd.DataFrame({
        "train": x_train["acc_y_mean"].groupby(y_train).mean(),
        "validation": x_validation["acc_y_mean"].groupby(y_validation).mean(),
    })
    table["change"] = table["validation"] - table["train"]
    print("\nAverage acc_y (g), it depends on the sensor orientation:")
    print(table.round(2))


def main():
    """Run the evaluation, one part after the other."""
    pd.set_option("display.width", 120)
    set_graph_style()

    x_train, y_train = load_set("train")
    x_validation, y_validation = load_set("validation")

    show_overfitting()

    all_predictions = {}
    for name in MODEL_NAMES:
        model = joblib.load(MODEL_FOLDER / f"{name}.joblib")
        predictions = model.predict(x_validation)
        show_report(name, y_validation, predictions)
        all_predictions[name] = predictions

    plot_confusion_matrices(y_validation, all_predictions)
    show_orientation_change(x_train, y_train, x_validation, y_validation)


if __name__ == "__main__":
    main()
