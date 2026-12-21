import pytest

from visqc.metrics import binary_metrics


def test_counts_and_rates():
    y_true = ["NOK"] * 10 + ["OK"] * 10
    y_pred = ["NOK"] * 8 + ["OK"] * 2 + ["OK"] * 9 + ["NOK"] * 1
    m = binary_metrics(y_true, y_pred)
    assert (m["tp"], m["fn_yanlis_kabul"], m["fp_yanlis_ret"], m["tn"]) == (8, 2, 1, 9)
    assert m["accuracy"] == 0.85
    assert m["precision"] == round(8 / 9, 4)
    assert m["recall"] == 0.8
    assert m["miss_rate"] == 0.2
    assert m["false_reject_rate"] == 0.1
    assert m["f1"] == pytest.approx(2 * (8 / 9) * 0.8 / ((8 / 9) + 0.8), abs=1e-3)


def test_no_positive_predictions_gives_none_precision():
    m = binary_metrics(["OK", "NOK"], ["OK", "OK"])
    assert m["precision"] is None
    assert m["recall"] == 0.0
    assert m["f1"] == 0.0


def test_rejects_bad_labels():
    with pytest.raises(ValueError):
        binary_metrics(["OK"], ["maybe"])
