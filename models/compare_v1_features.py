"""Compare combined word and character TF-IDF within V1."""
import pandas as pd
from sklearn.base import clone
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import FeatureUnion

from models.v1_tfidf import ROOT, audit_splits, evaluate, load_dataset, load_model, save_model


def main():
    train = load_dataset(ROOT / "data/train.csv")
    baseline = clone(load_model(ROOT / "models/v1_tuned_model.joblib"))
    word = clone(baseline.named_steps["tfidf"])
    char = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True)
    combined = FeatureUnion([("word", word), ("char", char)])
    grid = [
        {"tfidf": [word], "classifier__C": [10, 30, 100]},
        {
            "tfidf": [combined],
            "tfidf__word__ngram_range": [(1, 1), (1, 2)],
            "tfidf__transformer_weights": [{"word": 1, "char": weight} for weight in (0.5, 1, 2)],
            "classifier__C": [1, 10, 30, 100],
        },
    ]
    search = GridSearchCV(baseline, grid, scoring="f1_macro", error_score="raise",
                          cv=StratifiedKFold(5, shuffle=True, random_state=42))
    search.fit(train["text"], train["category"])
    scores = pd.DataFrame(search.cv_results_).drop(columns=[
        "mean_fit_time", "std_fit_time", "mean_score_time", "std_score_time"
    ])
    print("Tuned baseline CV", scores.loc[0, "mean_test_score"])
    print("Selected", search.best_params_, "CV", search.best_score_)
    print("Best combined CV", scores.loc[3:, "mean_test_score"].max())
    validation = load_dataset(ROOT / "data/validation.csv")
    audit_splits(train, validation)
    predictions, report, matrix = evaluate(search.best_estimator_, validation)
    previous = pd.read_csv(ROOT / "results/v1_tuned_predictions.csv", keep_default_na=False)
    keys = ["text", "actual_category"]
    if not previous[keys].equals(predictions[keys]):
        raise ValueError("Tuned baseline predictions do not match the validation split")
    was_correct = previous["actual_category"] == previous["predicted_category"]
    print("Fixed", int((~was_correct & predictions["correct"]).sum()),
          "new mistakes", int((was_correct & ~predictions["correct"]).sum()))
    print("Accuracy", report["accuracy"], "macro-F1", report["macro avg"]["f1-score"])
    print(matrix)
    for row in previous.loc[~was_correct].sort_values("max_probability", ascending=False).itertuples():
        print(row.actual_category, "->", row.predicted_category, round(row.max_probability, 3), row.text)
    scores.to_csv(ROOT / "results/v1_hybrid_cv.csv", index=False)
    predictions.to_csv(ROOT / "results/v1_hybrid_search_predictions.csv", index=False)
    save_model(search.best_estimator_, ROOT / "models/v1_hybrid_search_model.joblib")


if __name__ == "__main__":
    main()

