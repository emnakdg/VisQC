import cv2
import numpy as np

from visqc.decision import Detection
from visqc.preprocess import Preprocessor, predict_frame, shift


def scene(bg=150, card=95, label=235, scale=1.0):
    """504x720 gri fon üzerinde koyu kart görüntüsü ve altında beyaz etiket şeridi."""
    f = np.full((720, 504, 3), bg, np.uint8)
    rng = np.random.default_rng(0)
    tex = np.clip(card + rng.normal(0, 20, (400, 400)), 0, 255).astype(np.uint8)
    f[100:500, 50:450] = tex[..., None]
    f[500:550, 50:450] = label
    return np.clip(f.astype(np.float32) * scale, 0, 255).astype(np.uint8)


def test_find_card_excludes_label_and_background():
    x, y, w, h = Preprocessor(enabled=True).find_card(scene())
    assert 50 <= x <= 70 and 100 <= y <= 120
    assert x + w <= 450 and y + h <= 500  # etiket (y >= 500) dışarıda


def test_find_card_adapts_to_dim_light():
    box = Preprocessor(enabled=True).find_card(scene(scale=0.4))
    assert box is not None and box[1] + box[3] <= 500


def test_no_card_falls_back_to_full_frame():
    f = np.full((720, 504, 3), 150, np.uint8)
    img, off, found = Preprocessor(enabled=True).apply(f)
    assert found is False and off == (0, 0) and img.shape[:2] == (720, 504)


def test_apply_gray_blur_and_disabled():
    f = scene()
    img, off, found = Preprocessor(enabled=True, blur_sigma=1.5).apply(f)
    assert found is True and off[0] > 0
    assert (img[..., 0] == img[..., 1]).all() and (img[..., 1] == img[..., 2]).all()
    raw, off2, found2 = Preprocessor(enabled=False).apply(f)
    assert raw is f and off2 == (0, 0) and found2 is None


def test_shift_and_predict_frame_map_boxes_back():
    d = Detection(0, "patches", 0.9, (1.0, 2.0, 3.0, 4.0))
    assert shift([d], (10, 20))[0].xyxy == (11.0, 22.0, 13.0, 24.0)

    class FakeDet:
        def predict(self, img):
            return [Detection(0, "patches", 0.9, (0.0, 0.0, 5.0, 5.0))], 1.0

    pre = Preprocessor(enabled=True, blur_sigma=1.0)
    dets, ms, found = predict_frame(FakeDet(), pre, scene())
    x, y, _, _ = pre.find_card(scene())
    assert found and dets[0].xyxy[:2] == (x, y) and ms >= 0


def test_from_config_ignores_unknown_keys():
    p = Preprocessor.from_config({"enabled": True, "blur_sigma": 2, "bilinmeyen": 1})
    assert p.enabled and p.blur_sigma == 2
