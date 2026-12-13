"""Compare log-loss SGD with the existing word-and-character TF-IDF V1."""
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import SGDClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score

from models.v1_tfidf import ROOT, audit_splits, evaluate, load_dataset, load_model, save_model


def main():
    train = load_dataset(ROOT / "data/train.csv")
    results = ROOT / "results"
    lr = load_model(ROOT / "models/v1_hybrid_search_model.joblib")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    x, y = train["text"], train["category"]
    pipeline = clone(lr).set_params(
        classifier=SGDClassifier(loss="log_loss", random_state=42, max_iter=5000, tol=1e-5)
    )
    search = GridSearchCV(
        pipeline, {"classifier__alpha": [1e-2, 1e-3, 1e-4, 1e-5, 1e-6]},
        cv=cv, scoring="f1_macro", error_score="raise"
    )
    search.fit(x, y)
    best = search.best_estimator_
    print("Selected", search.best_params_, "CV macro-F1", search.best_score_)
    for seed in (7, 123, 2026):
        candidate = clone(best).set_params(classifier__random_state=seed)
        scores = cross_val_score(candidate, x, y, cv=cv, scoring="f1_macro", error_score="raise")
        print("Sensitivity seed", seed, "CV macro-F1", scores.mean())

    validation = load_dataset(ROOT / "data/validation.csv")
    audit_splits(train, validation)
    predictions, report, matrix = evaluate(best, validation)
    previous = pd.read_csv(results / "v1_hybrid_search_predictions.csv", keep_default_na=False)
    keys = ["text", "actual_category"]
    if not previous[keys].equals(predictions[keys]):
        raise ValueError("LR predictions do not align with the validation split")
    if list(previous["predicted_category"]) != list(lr.predict(validation["text"])):
        raise ValueError("Saved LR model disagrees with its prediction CSV")
    was_correct = previous["actual_category"] == previous["predicted_category"]
    fixed = ~was_correct & predictions["correct"]
    regressed = was_correct & ~predictions["correct"]
    print("Accuracy", report["accuracy"], "macro-F1", report["macro avg"]["f1-score"])
    print(matrix)
    print("Fixed", int(fixed.sum()), "new errors", int(regressed.sum()))
    print(predictions.loc[fixed | regressed, ["text", "actual_category", "predicted_category", "correct"]].to_string(index=False))

    scores = pd.DataFrame(search.cv_results_)
    scores.drop(columns=[name for name in scores if name.endswith("_time")]).to_csv(
        results / "v1_sgd_cv.csv", index=False)
    predictions.to_csv(results / "v1_sgd_predictions.csv", index=False, lineterminator="\n")
    save_model(best, ROOT / "models/v1_sgd_model.joblib")


if __name__ == "__main__":
    main()

