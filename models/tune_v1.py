"""Reproduce the train-only TF-IDF tuning experiment."""
import pandas as pd
from sklearn import metrics
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV, ParameterGrid, StratifiedKFold

from models.v1_tfidf import CATEGORIES, ROOT, audit_splits, evaluate, load_dataset, save_model, train_model


def main():
    train = load_dataset(ROOT / "data/train.csv")
    baseline = train_model(train)
    common = {
        "classifier__C": [1.0, 0.1, 10.0],
        "classifier__class_weight": [None, "balanced"],
        "tfidf__min_df": [1, 2],
    }
    grid = [
        {**common, "tfidf__analyzer": ["word"], "tfidf__ngram_range": [(1, 2), (1, 1)]},
        {**common, "tfidf__analyzer": ["char_wb"], "tfidf__ngram_range": [(2, 5)]},
    ]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    search = GridSearchCV(clone(baseline), grid, scoring="f1_macro", cv=cv,
                          return_train_score=True, error_score="raise")
    search.fit(train["text"], train["category"])
    scores = pd.DataFrame(search.cv_results_)
    original = next(i for i, params in enumerate(ParameterGrid(grid))
                    if all(baseline.get_params()[key] == value for key, value in params.items()))
    print("Original CV train/held-out", scores.loc[original, ["mean_train_score", "mean_test_score", "std_test_score"]].to_dict())
    print("Best CV train/held-out", scores.loc[search.best_index_, ["mean_train_score", "mean_test_score", "std_test_score"]].to_dict())
    print("Best parameters", search.best_params_)

    validation = load_dataset(ROOT / "data/validation.csv")
    audit_splits(train, validation)
    predictions, report, matrix = evaluate(search.best_estimator_, validation)
    for version in ("v0", "v1"):
        previous = pd.read_csv(ROOT / f"results/{version}_predictions.csv", keep_default_na=False)
        if not previous[["text", "actual_category"]].equals(predictions[["text", "actual_category"]]):
            raise ValueError(f"{version} predictions do not align with the validation split")
        actual = previous["actual_category"]
        predicted = previous["predicted_category"]
        correct = actual == predicted
        print(version, metrics.accuracy_score(actual, predicted),
              metrics.f1_score(actual, predicted, labels=CATEGORIES, average="macro"),
              "fixed", int((~correct & predictions["correct"]).sum()),
              "regressed", int((correct & ~predictions["correct"]).sum()))
    print("Tuned accuracy", report["accuracy"], "macro", report["macro avg"])
    print(matrix)
    print(pd.DataFrame(report).T.loc[list(CATEGORIES)])
    scores.drop(columns=[column for column in scores if column.endswith("_time")]).to_csv(
        ROOT / "results/v1_tuning_cv.csv", index=False)
    predictions.to_csv(ROOT / "results/v1_tuned_predictions.csv", index=False, lineterminator="\n")
    save_model(search.best_estimator_, ROOT / "models/v1_tuned_model.joblib")


if __name__ == "__main__":
    main()

