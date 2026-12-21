import pytest

from visqc.decision import NOK, OK, Detection, aggregate_part


def d(name="scratches", conf=0.9):
    return Detection(cls_id=5, cls_name=name, conf=conf, xyxy=(0, 0, 10, 10))


def test_no_detections_is_ok():
    r = aggregate_part([[], [], []], defect_conf=0.5, min_defect_frames=2)
    assert r.verdict == OK
    assert r.n_frames == 3 and r.n_defect_frames == 0
    assert r.defects == {}


def test_single_noisy_frame_is_not_enough():
    r = aggregate_part([[d()], [], [], [], []], defect_conf=0.5, min_defect_frames=2)
    assert r.verdict == OK
    assert r.defects == {}  # KABUL edilen parçada hata listelenmez


def test_defect_in_enough_frames_is_nok():
    frames = [[d(conf=0.6)], [], [d(conf=0.95), d("patches", 0.7)], [], []]
    r = aggregate_part(frames, defect_conf=0.5, min_defect_frames=2)
    assert r.verdict == NOK
    assert r.n_defect_frames == 2
    assert r.max_conf == 0.95
    assert r.defects == {"patches": 0.7, "scratches": 0.95}
    assert r.best_frame_index == 2


def test_low_confidence_boxes_are_ignored():
    r = aggregate_part([[d(conf=0.4)]] * 5, defect_conf=0.5, min_defect_frames=2)
    assert r.verdict == OK


def test_single_image_uses_threshold_of_one():
    # Gerçek görüntü testi: tek görüntü = tek parça
    assert aggregate_part([[d()]], defect_conf=0.5, min_defect_frames=3).verdict == NOK


def test_empty_part_raises():
    with pytest.raises(ValueError):
        aggregate_part([], 0.5, 1)
