"""Parça bazlı KABUL/RED değerlendirme metrikleri.

Pozitif sınıf = NOK (hatalı parça).
  TP: hatalı parça RED edildi        FN: hatalı parça KABUL edildi (yanlış kabul / kaçırma)
  FP: sağlam parça RED edildi (yanlış ret)   TN: sağlam parça KABUL edildi
"""

from __future__ import annotations

from .decision import NOK, OK


def _div(a: float, b: float) -> float | None:
    return round(a / b, 4) if b else None


def binary_metrics(y_true: list[str], y_pred: list[str]) -> dict:
    if len(y_true) != len(y_pred):
        raise ValueError("y_true ve y_pred aynı uzunlukta olmalı")
    for v in (*y_true, *y_pred):
        if v not in (OK, NOK):
            raise ValueError(f"Geçersiz etiket: {v!r} (OK ya da NOK olmalı)")

    tp = sum(t == NOK and p == NOK for t, p in zip(y_true, y_pred))
    fn = sum(t == NOK and p == OK for t, p in zip(y_true, y_pred))
    fp = sum(t == OK and p == NOK for t, p in zip(y_true, y_pred))
    tn = sum(t == OK and p == OK for t, p in zip(y_true, y_pred))
    n = len(y_true)

    precision = _div(tp, tp + fp)
    recall = _div(tp, tp + fn)
    f1 = _div(2 * precision * recall, precision + recall) if precision and recall else (0.0 if n else None)
    return {
        "n": n,
        "n_nok": tp + fn,
        "n_ok": fp + tn,
        "tp": tp,
        "fn_yanlis_kabul": fn,
        "fp_yanlis_ret": fp,
        "tn": tn,
        "accuracy": _div(tp + tn, n),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "miss_rate": _div(fn, tp + fn),          # hatalı parçayı kaçırma oranı
        "false_reject_rate": _div(fp, fp + tn),  # sağlam parçayı boşuna reddetme oranı
    }
