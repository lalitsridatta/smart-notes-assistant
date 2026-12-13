"""Compare V2 confidence thresholds with a learned out-of-scope class."""
import argparse
import re

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, cross_val_predict

from models.v2_minilm import CATEGORIES, ENCODER, ROOT, encode, load_dataset

OTHER_MODEL_PATH = ROOT / "models/v2_other_model.joblib"
OTHER = "Other"
WEIGHTS = (None, "balanced")
THRESHOLDS = np.arange(20, 61) / 100



SCHEDULE = r"monday|tuesday|wednesday|thursday|friday|saturday|sunday|tonight|tomorrow|the \d+(?:st|nd|rd|th)"
CITIES = r"bengaluru|chennai|delhi|jaipur|kochi|mumbai|pune"
SUBJECTS = r"biology|chemistry|economics|history|machine learning|mathematics|python|statistics"
PRODUCTS = r"water bottle|backpack|headphones|keyboard|desk lamp|laptop stand|notebook"


def template_key(text):
    text = text.casefold()
    text = re.sub(r"\b(?:on |by |this |for )?(?:" + SCHEDULE + r")\b", " <schedule>", text)
    for pattern, token in ((CITIES, "city"), (SUBJECTS, "subject"), (PRODUCTS, "product")):
        text = re.sub(r"\b(?:" + pattern + r")\b", f"<{token}>", text)
    text = re.sub(r"\?\s*(?=\d)", "", text)
    text = re.sub(r"\b\d+(?:,\d{3})*(?::\d{2})?(?:\s?(?:am|pm)|st|nd|rd|th)?\b", "<number>", text)
    return " ".join(text.rstrip(".!?").split())


def classifier(weight):
    return LogisticRegression(C=0.1, max_iter=1000, random_state=42, class_weight=weight)


def predict(probabilities, classes, threshold):
    real_columns = np.isin(classes, CATEGORIES)
    real = probabilities[:, real_columns]
    category = classes[real_columns][real.argmax(axis=1)]
    flagged = (classes[probabilities.argmax(axis=1)] == OTHER) | (real.max(axis=1) < threshold)
    return category, flagged


def select_settings(features, labels, groups=None):
    classes = np.unique(labels)
    regular = labels != OTHER
    if groups is None:
        splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    else:
        splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    cv = list(splitter.split(features, labels, groups))
    if groups is not None:
        for training, held_out in cv:
            assert not set(groups[training]).intersection(groups[held_out])
    candidates = []
    for weight in WEIGHTS:
        probabilities = cross_val_predict(
            classifier(weight), features, labels, cv=cv, method="predict_proba"
        )
        for threshold in THRESHOLDS:
            category, flagged = predict(probabilities, classes, threshold)
            false_positive = flagged[regular].mean()
            missed = (~flagged[~regular]).mean()
            accuracy = (category[regular] == labels[regular]).mean()
            score = (false_positive + missed, -accuracy, false_positive)
            candidates.append((score, weight, threshold))
    return min(candidates, key=lambda candidate: candidate[0])


def main():
    from sentence_transformers import SentenceTransformer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grouped", action="store_true")
    parser.add_argument("--save-model", action="store_true")
    parser.add_argument("--app-threshold", type=float, choices=(0.22, 0.25))
    args = parser.parse_args()

    train = load_dataset(ROOT / "data/train.csv")
    validation = load_dataset(ROOT / "data/validation.csv")
    scope = pd.read_csv(ROOT / "data/out_of_scope_examples.csv")["text"]
    fresh = pd.read_csv(ROOT / "data/v2_fresh_out_of_scope.csv")["text"]
    encoder = SentenceTransformer(ENCODER, device="cpu", local_files_only=True)
    train_x, validation_x, scope_x, fresh_x = [
        encode(encoder, notes) for notes in (train["text"], validation["text"], scope, fresh)
    ]
    features = np.concatenate((train_x, scope_x))
    labels = np.concatenate((train["category"], np.repeat(OTHER, len(scope))))
    groups = None
    if args.grouped:
        groups = np.array([template_key(note) for note in [*train["text"], *scope]])
        print(f"Grouped CV: {len(set(groups))} training groups across {len(groups)} notes")
    baseline = classifier(None).fit(train_x, train['category'])
    print("Method | Original flagged | Fresh flagged | Validation flagged | Validation correct")
    for threshold in (0.30, 0.35):
        outputs = [
            predict(baseline.predict_proba(x), baseline.classes_, threshold)
            for x in (scope_x, fresh_x, validation_x)
        ]
        correct = (outputs[-1][0] == validation["category"]).sum()
        print(f"Baseline {threshold:.2f} |", *(f"{flags.sum()}/{len(flags)} |" for _, flags in outputs),
              f"{correct}/{len(validation)}")
        print("Original misses:", scope[~outputs[0][1]].tolist())

    loo_flags = []
    shipped_loo_flags = []
    for index, note in enumerate(scope):
        keep = np.arange(len(labels)) != len(train) + index
        if groups is not None:
            keep = groups != groups[len(train) + index]
        _, weight, threshold = select_settings(
            features[keep], labels[keep], None if groups is None else groups[keep]
        )
        model = classifier(weight).fit(features[keep], labels[keep])
        category, flags = predict(model.predict_proba(scope_x[index:index + 1]), model.classes_, threshold)
        loo_flags.append(flags[0])
        if args.app_threshold is not None:
            _, shipped_flags = predict(
                model.predict_proba(scope_x[index:index + 1]), model.classes_, args.app_threshold
            )
            shipped_loo_flags.append(shipped_flags[0])
        print(f"LOO {index + 1:02d}: {weight}, {threshold:.2f}, {category[0]}, {flags[0]} | {note}")

    _, weight, threshold = select_settings(features, labels, groups)
    model = classifier(weight).fit(features, labels)
    _, fresh_flags = predict(model.predict_proba(fresh_x), model.classes_, threshold)
    category, validation_flags = predict(model.predict_proba(validation_x), model.classes_, threshold)
    correct = (category == validation["category"]).sum()
    print(f"Other ({weight}, {threshold:.2f}) | {sum(loo_flags)}/{len(scope)} | "
          f"{fresh_flags.sum()}/{len(fresh)} | {validation_flags.sum()}/{len(validation)} | "
          f"{correct}/{len(validation)}")
    print("Fresh misses:", fresh[~fresh_flags].tolist())
    if args.app_threshold is not None:
        _, shipped_fresh = predict(model.predict_proba(fresh_x), model.classes_, args.app_threshold)
        _, shipped_validation = predict(
            model.predict_proba(validation_x), model.classes_, args.app_threshold
        )
        print(f"Shipped {args.app_threshold:.2f} | {sum(shipped_loo_flags)}/{len(scope)} | "
              f"{shipped_fresh.sum()}/{len(fresh)} | {shipped_validation.sum()}/{len(validation)} | "
              f"{correct}/{len(validation)}")
    if args.save_model:
        joblib.dump((model, float(threshold) if args.app_threshold is None else args.app_threshold), OTHER_MODEL_PATH)


if __name__ == "__main__":
    main()
