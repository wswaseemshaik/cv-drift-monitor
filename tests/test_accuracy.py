from pathlib import Path

from cvdrift.accuracy import compare


EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


def test_accuracy_delta_recall():
    ad = compare(
        EXAMPLES / "baseline_labels.json",
        EXAMPLES / "monitor_labels.json",
    )
    # baseline: perfect recall on both classes
    assert ad.baseline["object"].recall == 1.0
    # monitor: recall dropped on both classes (several empty preds)
    assert ad.monitor["object"].recall < 1.0
    assert ad.delta_recall["object"] < 0
