import json


def test_model_accuracy():
    with open("models/metrics.json", "r") as f:
        metrics = json.load(f)

    assert "accuracy" in metrics
    assert metrics["accuracy"] >= 0.70
