import pytest

from models.v0_baseline import CATEGORIES, KeywordClassifier


@pytest.fixture
def classifier():
    return KeywordClassifier(["Study", "Money", "Travel", "Money", "Shopping"])


@pytest.mark.parametrize(("note", "expected"), [
    ("Finish the assignment", "Study"),
    ("Pay the bill", "Money"),
    ("Check my FLIGHT", "Travel"),
    ("Use the coupons", "Shopping"),
])
def test_keyword_classification(classifier, note, expected):
    assert classifier.predict(note)[0] == expected


def test_whole_words(classifier):
    category, _, scores = classifier.predict("training, bookstore, gifted")
    assert category == "Money"
    assert sum(scores.values()) == 0


def test_multiple_categories_and_distinct_keywords(classifier):
    category, matches, scores = classifier.predict("Pay for hotel hotels hotel and flights")
    assert category == "Travel"
    assert scores == {"Study": 0, "Money": 1, "Travel": 2, "Shopping": 0}
    assert matches["Travel"] == ["flights", "hotel", "hotels"]


def test_tie_uses_frequency_then_fixed_order(classifier):
    assert classifier.predict("pay for a flight")[0] == "Money"
    assert classifier.predict("exam on the flight")[0] == "Study"
    assert KeywordClassifier(["Travel", "Travel", "Study"]).predict("exam on the flight")[0] == "Travel"


@pytest.mark.parametrize("note", ["", "?!", "Call grandma", "pay", "exam", "flight", "coupon"])
def test_supported_category(classifier, note):
    assert classifier.predict(note)[0] in CATEGORIES


def test_majority_fallback(classifier):
    assert classifier.predict("Call grandma")[0] == "Money"
    assert KeywordClassifier(["Money", "Study"]).predict("")[0] == "Study"

