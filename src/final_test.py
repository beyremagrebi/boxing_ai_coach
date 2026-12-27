"""
Boxing AI - Step 7: Final evaluation

The final model is the KNN trained in Step 4. It had the best scores on the
validation set, before and after the optimization test.

This script evaluates it on the test set. The test set was never used to
train or to choose a model, so this score is the fairest one we have.
After this step, we do not change the model anymore.

How to run it, from the project folder:
    poetry run final_test
"""

import joblib          # load a saved model
import pandas as pd    # tables
from sklearn.metrics import classification_report

from config import MODEL_FOLDER, RESULTS_FOLDER
from data_loader import load_set
from train import calculate_scores
from visualization import plot_final_confusion_matrix, set_graph_style

FINAL_MODEL = "knn"


def show_test_scores(x_test, y_test):
    """Compare the baseline and the final model on the test set."""
    for name in ["baseline", FINAL_MODEL]:
        model = joblib.load(MODEL_FOLDER / f"{name}.joblib")
        accuracy, f1 = calculate_scores(model, x_test, y_test)
        print(f"{name}: accuracy = {accuracy:.3f}, F1 = {f1:.3f}")


def show_test_report(y_test, predictions):
    """Print and save precision, recall and F1-score for each punch."""
    print("\nReport for the final model (test set):")
    print(classification_report(y_test, predictions, digits=2))
    report = classification_report(y_test, predictions, output_dict=True)
    table = pd.DataFrame(report).T.round(3)    # .T swaps rows and columns
    table.to_csv(RESULTS_FOLDER / "test_report.csv")


def show_hand_mistakes(y_test, predictions):
    """Count the mistakes where only the hand (lead or rear) is wrong."""
    # "Lead_jab" -> "jab": we keep only the technique
    real_technique = y_test.str.split("_").str[1]
    predicted_technique = pd.Series(predictions).str.split("_").str[1]

    is_mistake = y_test != predictions
    is_same_technique = real_technique == predicted_technique
    print("\nMistakes:", is_mistake.sum(), "of", len(y_test), "windows")
    print("Right technique but wrong hand:",
          (is_mistake & is_same_technique).sum())
    print("Accuracy if we ignore the hand:",
          round(is_same_technique.mean(), 3))


def show_all_experiments(test_accuracy, test_f1):
    """Put all the experiments of the project in one table."""
    first = pd.read_csv(RESULTS_FOLDER / "scores_before_optimization.csv")
    second = pd.read_csv(RESULTS_FOLDER / "scores_optimization.csv")

    first["experiment"] = first["model"] + " (24 features)"
    after = second[second["version"] == "after"].copy()
    after["experiment"] = after["model"] + " (no orientation, 21 features)"

    table = pd.concat([first, after])[["experiment", "validation_accuracy",
                                       "validation_f1"]]
    # Only the final model has a test score. The other cells stay empty.
    is_final = table["experiment"] == f"{FINAL_MODEL} (24 features)"
    table.loc[is_final, "test_accuracy"] = round(test_accuracy, 3)
    table.loc[is_final, "test_f1"] = round(test_f1, 3)

    print("\nAll experiments:")
    print(table.to_string(index=False, na_rep="-"))
    table.to_csv(RESULTS_FOLDER / "all_experiments.csv", index=False)


def main():
    """Evaluate the final model on the test set."""
    set_graph_style()
    x_test, y_test = load_set("test")
    print("Test windows and features:", x_test.shape)
    show_test_scores(x_test, y_test)

    model = joblib.load(MODEL_FOLDER / f"{FINAL_MODEL}.joblib")
    predictions = model.predict(x_test)
    show_test_report(y_test, predictions)
    plot_final_confusion_matrix(y_test, predictions)
    show_hand_mistakes(y_test, predictions)

    test_accuracy, test_f1 = calculate_scores(model, x_test, y_test)
    show_all_experiments(test_accuracy, test_f1)


if __name__ == "__main__":
    main()
