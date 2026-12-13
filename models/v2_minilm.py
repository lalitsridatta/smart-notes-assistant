"""Train and evaluate V2 using frozen MiniLM embeddings."""
import argparse

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from models.v1_tfidf import CATEGORIES, ROOT, audit_splits, load_dataset, load_model, save_model

ENCODER = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_PATH = ROOT / "models/v2_minilm_model.joblib"


def encode(encoder, texts):
    return encoder.encode(list(texts), normalize_embeddings=True, show_progress_bar=False)


def main():
    from sentence_transformers import SentenceTransformer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predict", metavar="NOTE")
    args = parser.parse_args()
    if args.predict is not None and not args.predict.strip():
        parser.error("Note must contain non-whitespace text")

    encoder = SentenceTransformer(ENCODER, device="cpu", local_files_only=True)
    if args.predict is not None:
        model = load_model(MODEL_PATH)
        features = encode(encoder, [args.predict])
        print(model.predict(features)[0])
        print(dict(zip(model.classes_, model.predict_proba(features)[0])))
        return

    train = load_dataset(ROOT / "data/train.csv")
    search = GridSearchCV(
        LogisticRegression(max_iter=1000, random_state=42),
        {"C": [0.1, 1, 10, 100]},
        scoring="f1_macro",
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        error_score="raise",
    )
    search.fit(encode(encoder, train["text"]), train["category"])
    print("Selected by training CV", search.best_params_, search.best_score_)

    validation = load_dataset(ROOT / "data/validation.csv")
    audit_splits(train, validation)
    features = encode(encoder, validation["text"])
    model = search.best_estimator_
    actual = validation["category"]
    predicted = model.predict(features)
    probabilities = pd.DataFrame(model.predict_proba(features), columns=model.classes_)
    predictions = pd.DataFrame({
        "text": validation["text"], "actual_category": actual, "predicted_category": predicted,
        "max_probability": probabilities.max(axis=1),
        **{f"{label.lower()}_probability": probabilities[label] for label in CATEGORIES},
        "correct": actual == predicted,
    })
    print(classification_report(actual, predicted, labels=CATEGORIES, digits=4, zero_division=0))
    print(pd.DataFrame(confusion_matrix(actual, predicted, labels=CATEGORIES),
                       index=CATEGORIES, columns=CATEGORIES))
    results = ROOT / "results"
    keys = ["text", "actual_category"]
    comparison = predictions[keys].copy()
    for version, file in [
        ("v0", "v0_predictions.csv"),
        ("v1", "v1_hybrid_search_predictions.csv"),
    ]:
        prior = pd.read_csv(results / file, keep_default_na=False)
        if not prior[keys].equals(predictions[keys]):
            raise ValueError(f"{version} predictions do not align with validation")
        comparison[version] = prior["predicted_category"]
    comparison["v2"] = predicted
    was_correct = comparison["v1"] == actual
    print("Correct", int(predictions["correct"].sum()),
          "V1 errors fixed", int((~was_correct & predictions["correct"]).sum()),
          "new errors", int((was_correct & ~predictions["correct"]).sum()))
    print(comparison.loc[(~predictions["correct"]) | (~was_correct)].to_string(index=False))
    scores = pd.DataFrame(search.cv_results_)
    scores.drop(columns=[name for name in scores if name.endswith("_time")]).to_csv(
        results / "v2_minilm_cv.csv", index=False)
    predictions.to_csv(results / "v2_minilm_predictions.csv", index=False, lineterminator="\n")
    save_model(model, MODEL_PATH)


if __name__ == "__main__":
    main()

