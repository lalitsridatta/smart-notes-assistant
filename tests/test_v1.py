import pytest

from models import v1_tfidf as v1


@pytest.fixture(scope="module")
def dataset():
    return v1.load_dataset(v1.ROOT / "data/train.csv")


@pytest.fixture(scope="module")
def model(dataset):
    return v1.train_model(dataset)


def test_supplied_datasets(dataset):
    validation = v1.load_dataset(v1.ROOT / "data/validation.csv")
    assert dataset.category.value_counts().to_dict() == {
        "Study": 48, "Travel": 39, "Money": 36, "Shopping": 33,
    }
    assert validation.category.value_counts().to_dict() == {
        "Study": 15, "Travel": 13, "Money": 11, "Shopping": 11,
    }
    v1.audit_splits(dataset, validation)


@pytest.mark.parametrize("row", [",Study", "Read notes,", "Read notes,Other"])
def test_invalid_dataset(tmp_path, row):
    path = tmp_path / "invalid.csv"
    path.write_text(f"text,category\n{row}\n", encoding="utf-8")
    with pytest.raises(ValueError):
        v1.load_dataset(path)


def test_trained_pipeline_and_probabilities(model):
    note = "Finish the mathematics assignment tonight."
    assert v1.predict_category(model, note) == "Study"
    probabilities = v1.class_probabilities(model, note)
    assert set(probabilities) == set(v1.CATEGORIES)
    assert all(0 <= value <= 1 for value in probabilities.values())
    assert sum(probabilities.values()) == pytest.approx(1)
    assert max(probabilities, key=probabilities.get) == v1.predict_category(model, note)


@pytest.mark.parametrize(("note", "error"), [("", ValueError), ("  ", ValueError), (None, TypeError), (42, TypeError)])
def test_invalid_inference(model, note, error):
    for predict in (v1.predict_category, v1.class_probabilities):
        with pytest.raises(error):
            predict(model, note)


def test_roundtrip_and_retraining(model, dataset, tmp_path):
    path = tmp_path / "test.joblib"
    v1.save_model(model, path)
    reloaded = v1.load_model(path)
    retrained = v1.train_model(dataset)
    note = "Confirm the bus seat for Pune."
    for candidate in (reloaded, retrained):
        assert v1.predict_category(candidate, note) == v1.predict_category(model, note)
        assert v1.class_probabilities(candidate, note) == pytest.approx(v1.class_probabilities(model, note))


def test_validation_does_not_fit_pipeline(model, dataset):
    validation = v1.load_dataset(v1.ROOT / "data/validation.csv")
    validation.loc[0, "text"] = "validationonlytoken"
    vectorizer = model.named_steps["tfidf"]
    vocabulary = vectorizer.vocabulary_.copy()
    idf = vectorizer.idf_.copy()
    analyzer = vectorizer.build_analyzer()
    assert set(vocabulary) == {token for text in dataset["text"] for token in analyzer(text)}
    v1.evaluate(model, validation)
    assert vectorizer.vocabulary_ == vocabulary
    assert vectorizer.idf_ == pytest.approx(idf)


def test_overlap_is_rejected(dataset):
    validation = dataset.iloc[:1].copy()
    validation.loc[0, "text"] = f"  {validation.loc[0, 'text'].upper()} "
    with pytest.raises(ValueError, match="share normalized"):
        v1.audit_splits(dataset, validation)

