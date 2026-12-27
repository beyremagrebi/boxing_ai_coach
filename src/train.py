"""
Boxing AI - Step 4: Machine Learning

This script trains three models and compares them:
1. Baseline: always answers the most common punch (it learns nothing)
2. KNN: looks at the 5 most similar training windows
3. Random Forest: 100 decision trees that vote

The models learn from the training set only.
They are compared on the validation set.
The test set is NOT used here. We keep it for the final evaluation.

How to run it, from the project folder:
    poetry run train
"""

import joblib          # save a trained model in a file
import pandas as pd    # tables
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from config import MODEL_FOLDER, RANDOM_STATE, RESULTS_FOLDER
from data_loader import load_set


def create_models():
    """Create the three models. They have not learned anything yet."""
    return {
        "baseline": DummyClassifier(strategy="most_frequent"),

        # KNN compares distances, so all features need the same scale.
        # The pipeline learns the scaling from the training data only.
        "knn": make_pipeline(StandardScaler(),
                             KNeighborsClassifier(n_neighbors=5)),

        # Trees compare one feature at a time, so no scaling is needed
        "random_forest": RandomForestClassifier(n_estimators=100,
                                                random_state=RANDOM_STATE),
    }


def calculate_scores(model, x, y):
    """Return the accuracy and the average F1-score of a trained model."""
    predictions = model.predict(x)
    accuracy = accuracy_score(y, predictions)
    # macro = calculate F1 for each punch, then take the simple average
    f1 = f1_score(y, predictions, average="macro")
    return accuracy, f1


def save_model(name, model):
    """Save a trained model in the models folder."""
    MODEL_FOLDER.mkdir(parents=True, exist_ok=True)   # create if missing
    joblib.dump(model, MODEL_FOLDER / f"{name}.joblib")


def save_results(results):
    """Save the table of scores ("before optimization")."""
    RESULTS_FOLDER.mkdir(parents=True, exist_ok=True)
    results.to_csv(RESULTS_FOLDER / "scores_before_optimization.csv",
                   index=False)


def main():
    """Train each model, calculate its scores and save everything."""
    pd.set_option("display.width", 120)

    # x = the 24 features, y = the punch type (the answer)
    x_train, y_train = load_set("train")
    x_validation, y_validation = load_set("validation")
    print("Training windows and features:", x_train.shape)
    print("Validation windows and features:", x_validation.shape)

    rows = []
    for name, model in create_models().items():
        model.fit(x_train, y_train)    # the model learns here
        save_model(name, model)

        train_accuracy, train_f1 = calculate_scores(model, x_train, y_train)
        validation_accuracy, validation_f1 = calculate_scores(
            model, x_validation, y_validation)

        rows.append({"model": name,
                     "train_accuracy": train_accuracy,
                     "validation_accuracy": validation_accuracy,
                     "train_f1": train_f1,
                     "validation_f1": validation_f1})

    results = pd.DataFrame(rows).round(3)
    print("\nScores (0 = always wrong, 1 = perfect):")
    print(results)
    save_results(results)


if __name__ == "__main__":
    main()
