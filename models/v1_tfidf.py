"""Train, evaluate, and run the TF-IDF classification baseline."""
import argparse

import joblib
import pandas as pd
from sklearn import metrics
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from models.v0_baseline import CATEGORIES, ROOT

MODEL_PATH = ROOT / "models/v1_model.joblib"


def load_dataset(path):
    notes = pd.read_csv(path, keep_default_na=False)
    if list(notes.columns) != ["text", "category"] or notes.empty:
        raise ValueError(f"{path}: expected a nonempty text,category CSV")
    if not notes["text"].map(lambda value: isinstance(value, str) and bool(value.strip())).all():
        raise ValueError(f"{path}: missing or invalid note text")
    if not notes["category"].isin(CATEGORIES).all():
        raise ValueError(f"{path}: missing or invalid category")
    return notes


def audit_splits(train, validation):
    """Check overlap after ignoring case and whitespace. Report within-split repeats."""
    normalized = [notes["text"].str.casefold().str.split().str.join(" ") for notes in (train, validation)]
    for name, notes, texts in zip(("Train", "Validation"), (train, validation), normalized):
        if pd.DataFrame({"text": texts, "category": notes["category"]}).groupby("text")["category"].nunique().gt(1).any():
            raise ValueError(f"{name}: conflicting labels for repeated text")
        print(f"{name}: {len(notes)} rows, {notes['category'].value_counts().to_dict()}, "
              f"{int(notes.duplicated().sum())} exact duplicate rows, "
              f"{int(texts.duplicated().sum())} normalized text repeats")
    if set(normalized[0]) & set(normalized[1]):
        raise ValueError("Training and validation share normalized note text")
    print("Normalized text overlap: 0")


def train_model(train):
    if set(train["category"]) != set(CATEGORIES):
        raise ValueError("Training data must contain all four categories")
    model = Pipeline([
        ("tfidf", TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=1, sublinear_tf=True)),
        ("classifier", LogisticRegression(C=1.0, max_iter=1000, random_state=42, solver="lbfgs")),
    ])
    return model.fit(train["text"], train["category"])


def _validate_text(text):
    if not isinstance(text, str):
        raise TypeError("Note must be a string")
    if not text.strip():
        raise ValueError("Note must contain non-whitespace text")


def predict_category(model, text):
    _validate_text(text)
    return model.predict([text])[0]


def class_probabilities(model, text):
    _validate_text(text)
    return dict(zip(model.classes_, model.predict_proba([text])[0]))


def save_model(model, path=MODEL_PATH):
    joblib.dump(model, path)


def load_model(path=MODEL_PATH):
    """Load a trusted local artifact produced by this project."""
    return joblib.load(path)


def evaluate(model, validation):
    actual = validation["category"]
    predicted = model.predict(validation["text"])
    probabilities = pd.DataFrame(model.predict_proba(validation["text"]), columns=model.classes_,
                                 index=validation.index)
    predictions = pd.DataFrame({
        "text": validation["text"],
        "actual_category": actual,
        "predicted_category": predicted,
        "max_probability": probabilities.max(axis=1),
        **{f"{label.lower()}_probability": probabilities[label] for label in CATEGORIES},
        "correct": actual == predicted,
    })
    report = metrics.classification_report(actual, predicted, labels=CATEGORIES,
                                           output_dict=True, zero_division=0)
    matrix = pd.DataFrame(metrics.confusion_matrix(actual, predicted, labels=CATEGORIES),
                          index=CATEGORIES, columns=CATEGORIES)
    return predictions, report, matrix


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predict", metavar="NOTE", help="Classify one note using the saved pipeline")
    args = parser.parse_args()
    if args.predict is not None:
        try:
            _validate_text(args.predict)
        except ValueError as error:
            parser.error(str(error))
        model = load_model()
        print(predict_category(model, args.predict))
        print(class_probabilities(model, args.predict))
        return

    train = load_dataset(ROOT / "data/train.csv")
    validation = load_dataset(ROOT / "data/validation.csv")
    audit_splits(train, validation)
    model = train_model(train)
    predictions, report, matrix = evaluate(model, validation)
    output = ROOT / "results/v1_predictions.csv"
    output.parent.mkdir(exist_ok=True)
    predictions.to_csv(output, index=False, lineterminator="\n")
    save_model(model)

    print(f"Accuracy: {report['accuracy']:.4f}")
    print(pd.DataFrame(report).T.loc[[*CATEGORIES, "macro avg"]].round(4))
    print("Confusion matrix (rows actual, columns predicted)")
    print(matrix)
    correct = int(predictions["correct"].sum())
    print(f"Correct: {correct} | Incorrect: {len(predictions) - correct}")
    print(MODEL_PATH.relative_to(ROOT), output.relative_to(ROOT))


if __name__ == "__main__":
    main()

