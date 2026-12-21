import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from analyze_errors import iou, match  # noqa: E402
from evaluate_severstal import auc, rle_mask, wilson  # noqa: E402

from visqc.decision import Detection  # noqa: E402


def test_rle_is_column_major_and_one_based():
    m = rle_mask("2 2 5 1", 4, 3)  # 1. sütunda 2-3. satır, 2. sütunda 1. satır
    assert m.sum() == 3 and m[1, 0] == m[2, 0] == m[0, 1] == 1


def test_auc_and_wilson():
    assert auc([2, 3], [0, 1]) == 1.0 and auc([1], [1]) == 0.5
    lo, hi = wilson(50, 100)
    assert 0.40 < lo < 0.5 < hi < 0.60


def test_match_is_one_to_one():
    box = (0, 0, 10, 10)
    gts = [dict(cls="a", box=box)]
    dets = [Detection(0, "a", 0.9, box), Detection(0, "a", 0.8, box), Detection(1, "b", 0.99, box)]
    assert np.isclose(iou(box, (0, 0, 10, 5)), 0.5)
    assert match(gts, dets, 0.5) == {0: 0}


def test_threshold_rule_prefers_closest_to_half():
    from evaluate_fresh import pick_threshold

    t, ba = pick_threshold([0.1, 0.1], [0.4, 0.4], [0.4, 0.4])
    assert ba == 1.0 and t == 0.4
