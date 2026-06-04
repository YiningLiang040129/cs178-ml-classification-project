from __future__ import annotations

import argparse

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline

from data_preprocessing import load_dataset, make_train_val_test_split
from evaluate import evaluate_classifier, save_confusion_matrix, save_model_comparison
from utils import ensure_output_dirs


RANDOM_STATE = 42


def build_model_grids(preprocessor):
    return {
        "kNN": {
            "pipeline": Pipeline(
                steps=[
                    ("preprocessor", preprocessor),
                    ("model", KNeighborsClassifier()),
                ]
            ),
            "params": {
                "model__n_neighbors": [3, 5, 9],
                "model__weights": ["uniform", "distance"],
            },
        },
        "Logistic Regression": {
            "pipeline": Pipeline(
                steps=[
                    ("preprocessor", preprocessor),
                    ("model", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
                ]
            ),
            "params": {
                "model__C": [0.1, 1.0, 10.0],
                "model__class_weight": [None, "balanced"],
            },
        },
        "MLP": {
            "pipeline": Pipeline(
                steps=[
                    ("preprocessor", preprocessor),
                    ("model", MLPClassifier(max_iter=40, random_state=RANDOM_STATE)),
                ]
            ),
            "params": {
                "model__hidden_layer_sizes": [(64,), (64, 32)],
                "model__alpha": [0.0001, 0.001],
            },
        },
        "Random Forest": {
            "pipeline": Pipeline(
                steps=[
                    ("preprocessor", preprocessor),
                    ("model", RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1)),
                ]
            ),
            "params": {
                "model__n_estimators": [100, 200],
                "model__max_depth": [None, 12],
                "model__min_samples_leaf": [1, 5],
            },
        },
    }


def train_with_grid_search(X_train, y_train, pipeline, params):
    search = GridSearchCV(
        pipeline,
        param_grid=params,
        scoring="f1_weighted",
        cv=3,
        n_jobs=-1,
        verbose=1,
    )
    search.fit(X_train, y_train)
    return search


def run_experiments(data_path: str):
    ensure_output_dirs()
    df = load_dataset(data_path)
    split = make_train_val_test_split(df)

    results = []
    searches = {}
    for model_name, config in build_model_grids(split.preprocessor).items():
        print(f"Training {model_name}...")
        search = train_with_grid_search(
            split.X_train,
            split.y_train,
            config["pipeline"],
            config["params"],
        )
        searches[model_name] = search
        metrics = evaluate_classifier(search.best_estimator_, split.X_test, split.y_test, model_name)
        metrics["best_params"] = search.best_params_
        results.append(metrics)
        save_confusion_matrix(search.best_estimator_, split.X_test, split.y_test, model_name)

    output_path = save_model_comparison(results)
    print(f"Saved model comparison to {output_path}")
    return searches, results


def parse_args():
    parser = argparse.ArgumentParser(description="Train CS 178 classification models.")
    parser.add_argument("--data", required=True, help="Path to the input CSV dataset.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_experiments(args.data)
