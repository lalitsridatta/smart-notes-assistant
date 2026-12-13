"""Compare LinearSVC with the saved word-and-character TF-IDF V1."""
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.svm import LinearSVC

from models.v1_tfidf import CATEGORIES, ROOT, audit_splits, load_dataset, load_model, save_model


def main():
    train = load_dataset(ROOT / "data/train.csv")
    results = ROOT / "results"
    lr = load_model(ROOT / "models/v1_hybrid_search_model.joblib")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    x, y = train["text"], train["category"]
    lr_scores = cross_val_score(lr, x, y, cv=cv, scoring="f1_macro", error_score="raise")
    svm = clone(lr).set_params(classifier=LinearSVC(random_state=42, max_iter=20000))
    search = GridSearchCV(svm, {"classifier__C": [0.1, 0.3, 1, 3, 10, 30, 100]},
                          cv=cv, scoring="f1_macro", error_score="raise")
    search.fit(x, y)
    print("LR CV", lr_scores, lr_scores.mean())
    print("SVM CV", search.best_score_, search.best_params_)

    validation = load_dataset(ROOT / "data/validation.csv")
    audit_splits(train, validation)
    actual = validation["category"]
    previous = pd.read_csv(results / "v1_hybrid_search_predictions.csv", keep_default_na=False)
    if not previous["text"].equals(validation["text"]) or not previous["actual_category"].equals(actual):
        raise ValueError("LR predictions do not align with the validation split")
    if list(previous["predicted_category"]) != list(lr.predict(validation["text"])):
        raise ValueError("Saved LR model disagrees with its prediction CSV")

    best = search.best_estimator_
    predicted = best.predict(validation["text"])
    margins = pd.DataFrame(best.decision_function(validation["text"]), columns=best.classes_)
    predictions = pd.DataFrame({
        "text": validation["text"], "actual_category": actual, "predicted_category": predicted,
        **{f"{label.lower()}_decision_score": margins[label] for label in CATEGORIES},
        "correct": actual == predicted,
    })
    print(classification_report(actual, predicted, labels=CATEGORIES, digits=4, zero_division=0))
    matrix = confusion_matrix(actual, predicted, labels=CATEGORIES)
    print(pd.DataFrame(matrix, index=CATEGORIES, columns=CATEGORIES))
    lr_correct = previous["actual_category"] == previous["predicted_category"]
    fixed = ~lr_correct & predictions["correct"]
    regressed = lr_correct & ~predictions["correct"]
    print("Correct", int(predictions["correct"].sum()), "fixed", int(fixed.sum()),
          "new errors", int(regressed.sum()))
    print(predictions.loc[fixed | regressed, ["text", "actual_category", "predicted_category", "correct"]].to_string(index=False))
    scores = pd.DataFrame(search.cv_results_)
    scores.drop(columns=[name for name in scores if name.endswith("_time")]).to_csv(
        results / "v1_svm_cv.csv", index=False)
    predictions.to_csv(results / "v1_svm_predictions.csv", index=False, lineterminator="\n")
    save_model(best, ROOT / "models/v1_svm_model.joblib")


if __name__ == "__main__":
    main()

