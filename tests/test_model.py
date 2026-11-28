from src.data_loader import load_sample
from src.predict import predict
from src.train import build_models


def _trained(name):
    df = load_sample()
    model = build_models(max_features=5000)[name]
    return model.fit(df["review"], df["sentiment"])


def test_sample_data_is_balanced():
    counts = load_sample()["sentiment"].value_counts()
    assert set(counts.index) == {"positive", "negative"}
    assert counts["positive"] == counts["negative"]


def test_all_models_train_and_predict():
    for name in build_models(5000):
        model = _trained(name)
        assert set(model.predict(["great", "awful"])) <= {"positive", "negative"}


def test_obvious_reviews():
    model = _trained("Logistic Regression")
    results = predict(model, ["Brilliant, wonderful, I loved it",
                              "Boring, awful waste of time"])
    assert results[0]["sentiment"] == "positive"
    assert results[1]["sentiment"] == "negative"
    assert all(0.5 <= r["confidence"] <= 1 for r in results)


def test_svm_confidence_without_proba():
    results = predict(_trained("Linear SVM"), ["fantastic"])
    assert 0.5 <= results[0]["confidence"] <= 1
