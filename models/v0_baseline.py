"""Classify notes with hand-written keyword rules and evaluate the baseline.

Workflow when run with python -m models.v0_baseline:
1. Read the training labels to rank categories for tie-breaking.
2. Read the validation notes and score each note against the keyword rules.
3. Select the highest-scoring category. If scores tie, use the training
   label order. If every score is zero, this selects the training majority.
4. Save the predictions, matched keywords, and scores to a CSV.
5. Print accuracy, macro-F1, per-category metrics, and the confusion matrix.

The keyword rules are written by hand. Training note text is never used
to learn keywords or weights.
"""

import json
from pathlib import Path
import re

import pandas as pd
from sklearn import metrics

# Resolve dataset and output paths relative to the project.
ROOT = Path(__file__).resolve().parents[1]
CATEGORIES = ("Study", "Money", "Travel", "Shopping")

# Each space-separated group is worth one point. Slashes group equivalent
# forms, such as bill and bills, so they earn one point together.
RULES = {
    "Study": """revise/revision chapter/chapters test/tests exam/exams
        professor/professors assignment/assignments seminar/seminars lecture/lectures
        homework tutorial/tutorials textbook/textbooks class/classes syllabus/syllabi
        lab/labs quiz/quizzes course/courses""",
    "Money": """rent pay/paying payment/payments bank/banks banking statement/statements
        saving/savings account/accounts transfer/transfers salary/salaries
        bill/bills budget/budgets/budgeting insurance premium/premiums
        spending investment/investments money""",
    "Travel": """itinerary/itineraries holiday/holidays luggage trip/trips route/routes
        bus/buses train/trains departure/departures cab/cabs airport/airports
        plane/planes baggage flying hotel/hotels passport/passports
        flight/flights station/stations boarding reservation/reservations""",
    "Shopping": """buy/buying purchase/purchases/purchasing groceries delivery/deliveries
        supermarket/supermarkets discount/discounts coupon/coupons price/prices
        shopping gift/gifts return/returns/returning store/stores
        order/orders/ordered/ordering shipped parcel/parcels replacement/replacements""",
}
# Turn the readable rule strings into groups of tokens for exact matching.
KEYWORDS = {
    category: tuple(tuple(group.split("/")) for group in rules.split())
    for category, rules in RULES.items()
}


class KeywordClassifier:
    """Apply the same fixed rules to every note and explain the resulting scores."""

    def __init__(self, training_labels):
        """Rank categories by training label frequency for ties and fallback."""
        counts = pd.Series(training_labels).value_counts()
        # Python's sort is stable, so equal frequencies retain CATEGORIES order.
        self.priority = sorted(
            CATEGORIES, key=lambda category: counts.get(category, 0), reverse=True
        )

    def predict(self, text):
        """Return the winning category, matched words, and keyword counts.

        Lowercase the input and extract unique whole-word tokens. Each rule
        group with at least one matching token adds one point to its category.
        The scores count matching groups and are not probabilities.
        """
        tokens = set(re.findall(r"\b\w+\b", text.lower()))
        matches = {}
        scores = {}
        for category, groups in KEYWORDS.items():
            matched_groups = [tokens.intersection(group) for group in groups]
            scores[category] = sum(bool(group) for group in matched_groups)
            matches[category] = sorted(set().union(*matched_groups))
        # max keeps the first entry on a tie. All-zero scores select the majority.
        category = max(self.priority, key=scores.__getitem__)
        return category, matches, scores


def evaluate():
    """Run V0 on the validation split and export predictions and metrics.

    Use training labels for the priority order and validation labels only
    to check predictions. Track zero-match fallbacks separately from ties
    with positive scores because they represent different failure modes.
    """
    train = pd.read_csv(ROOT / "data/train.csv")
    classifier = KeywordClassifier(train["category"])
    validation = pd.read_csv(ROOT / "data/validation.csv")

    rows = []
    no_matches = tied = 0
    for note in validation.itertuples(index=False):
        predicted, matches, scores = classifier.predict(note.text)
        best = scores[predicted]
        no_matches += best == 0
        tied += best > 0 and list(scores.values()).count(best) > 1
        rows.append({
            "text": note.text,
            "actual_category": note.category,
            "predicted_category": predicted,
            "matched_keywords": json.dumps(matches),
            **{f"{label.lower()}_score": score for label, score in scores.items()},
            "correct": predicted == note.category,
        })

    # Save note-level evidence so individual mistakes can be inspected.
    predictions = pd.DataFrame(rows)
    output = ROOT / "results/v0_predictions.csv"
    output.parent.mkdir(exist_ok=True)
    predictions.to_csv(output, index=False, lineterminator="\n")
    actual = predictions["actual_category"]
    predicted = predictions["predicted_category"]
    correct = int(predictions["correct"].sum())
    print("Accuracy", f"{metrics.accuracy_score(actual, predicted):.4f}")
    print("Macro-F1", f"{metrics.f1_score(actual, predicted, labels=CATEGORIES, average='macro', zero_division=0):.4f}")
    report = metrics.classification_report(
        actual, predicted, labels=CATEGORIES, digits=4, zero_division=0
    )
    print(report)
    matrix = metrics.confusion_matrix(actual, predicted, labels=CATEGORIES)
    print("Confusion matrix (rows actual, columns predicted)")
    print(pd.DataFrame(matrix, index=CATEGORIES, columns=CATEGORIES))
    print(f"Correct {correct} | Incorrect {len(predictions) - correct}")
    print(f"No keyword matches {no_matches} | Positive-score ties {tied}")
    print(output.relative_to(ROOT))


# Importing the classifier does not run evaluation or write the results CSV.
if __name__ == "__main__":
    evaluate()

