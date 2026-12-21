import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from visqc.classes import NEU_CLASSES, class_from_filename, normalize_class
from visqc.dataset import (
    VocObject,
    assign_groups,
    collect_samples,
    find_cross_split_leaks,
    group_stratified_split,
    parse_voc,
    voc_box_to_yolo,
)
from visqc.hashing import detail_signature, similar_pairs

ROOT = Path(__file__).resolve().parent.parent

XML = """<annotation>
  <filename>{name}.jpg</filename>
  <size><width>200</width><height>200</height><depth>1</depth></size>
  <object><name>{cls}</name><bndbox><xmin>20</xmin><ymin>40</ymin><xmax>120</xmax><ymax>140</ymax></bndbox></object>
</annotation>
"""


def make_fake_neu(root: Path, per_class: int = 10, seed: int = 0) -> None:
    """NEU-DET benzeri klasör: ANNOTATIONS/ ve IMAGES/ altında rastgele dokulu görüntüler."""
    rng = np.random.default_rng(seed)
    (root / "ANNOTATIONS").mkdir(parents=True)
    (root / "IMAGES").mkdir(parents=True)
    for cls in NEU_CLASSES:
        for i in range(1, per_class + 1):
            name = f"{cls}_{i}"
            img = rng.integers(0, 256, (200, 200), dtype=np.uint8)
            cv2.imwrite(str(root / "IMAGES" / f"{name}.jpg"), img)
            (root / "ANNOTATIONS" / f"{name}.xml").write_text(XML.format(name=name, cls=cls), encoding="utf-8")


def test_class_names():
    assert normalize_class("Rolled_in_Scale") == "rolled-in_scale"
    assert class_from_filename("rolled-in_scale_12") == "rolled-in_scale"
    assert class_from_filename("pitted_surface_3") == "pitted_surface"
    with pytest.raises(ValueError):
        normalize_class("unknown")


def test_voc_box_to_yolo_and_clipping():
    cx, cy, w, h = voc_box_to_yolo(VocObject("scratches", 20, 40, 120, 140), 200, 200)
    assert (cx, cy, w, h) == pytest.approx((0.35, 0.45, 0.5, 0.5))
    # taşan ve ters kutu
    cx, cy, w, h = voc_box_to_yolo(VocObject("scratches", 250, 10, 150, -5), 200, 200)
    assert (cx, cy, w, h) == pytest.approx((0.875, 0.025, 0.25, 0.05))


def test_duplicates_stay_in_same_split(tmp_path):
    src = tmp_path / "neu"
    make_fake_neu(src, per_class=10)
    # aynı görüntünün farklı adla ikinci kopyası (sızıntı kaynağı)
    shutil.copy(src / "IMAGES" / "scratches_1.jpg", src / "IMAGES" / "scratches_99.jpg")
    (src / "ANNOTATIONS" / "scratches_99.xml").write_text(XML.format(name="scratches_99", cls="scratches"))

    samples, warnings = collect_samples(src)
    assert len(samples) == 61 and not warnings
    n_groups = assign_groups(samples)
    assert n_groups == 60
    group_stratified_split(samples, (0.7, 0.1, 0.2), seed=1)
    by_name = {s.image.stem: s for s in samples}
    assert by_name["scratches_1"].split == by_name["scratches_99"].split

    items = [(s.split, str(s.image), s.md5, s.sig) for s in samples]
    assert find_cross_split_leaks(items)["leak_free"]


def _texture(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    noise = cv2.GaussianBlur(rng.normal(0, 25, (200, 200)).astype(np.float32), (0, 0), 1.2)
    gradient = np.tile(np.linspace(60, 200, 200, dtype=np.float32), (200, 1))  # güçlü aydınlatma eğimi
    return np.clip(gradient + noise, 0, 255).astype(np.uint8)


def test_signature_ignores_shared_lighting_but_catches_resaved_copy():
    a, b = _texture(1), _texture(2)  # farklı dokular, aynı aydınlatma eğimi (dHash'in yanıldığı durum)
    ok, enc = cv2.imencode(".jpg", a, [cv2.IMWRITE_JPEG_QUALITY, 70])
    a_resaved = np.clip(cv2.imdecode(enc, cv2.IMREAD_GRAYSCALE).astype(np.int16) + 15, 0, 255).astype(np.uint8)
    sa, sb, sr = detail_signature(a), detail_signature(b), detail_signature(a_resaved)
    assert float(sa @ sb) < 0.3
    assert float(sa @ sr) > 0.9
    pairs = similar_pairs([sa, sb, sr], 0.8)
    assert [(i, j) for i, j, _ in pairs] == [(0, 2)]


def test_split_ratios_are_close_and_deterministic(tmp_path):
    src = tmp_path / "neu"
    make_fake_neu(src, per_class=20)
    samples, _ = collect_samples(src)
    assign_groups(samples)
    group_stratified_split(samples, (0.7, 0.1, 0.2), seed=42)
    first = {s.image.stem: s.split for s in samples}
    for cls in NEU_CLASSES:
        splits = [s.split for s in samples if s.label == cls]
        assert (splits.count("train"), splits.count("val"), splits.count("test")) == (14, 2, 4)
    group_stratified_split(samples, (0.7, 0.1, 0.2), seed=42)
    assert first == {s.image.stem: s.split for s in samples}


def _unit(*v):
    x = np.array(v, dtype=np.float32)
    return x / np.linalg.norm(x)


def test_leak_detector_flags_cross_split_copy():
    s1, s1_near, other = _unit(1, 0, 0), _unit(0.95, 0.05, 0), _unit(0, 0, 1)
    items = [("train", "a.jpg", "m1", s1), ("test", "b.jpg", "m1", s1), ("val", "c.jpg", "m2", s1_near),
             ("val", "d.jpg", "m3", other)]
    rep = find_cross_split_leaks(items, near_dup_threshold=0.8)
    assert not rep["leak_free"]
    assert len(rep["exact_cross_split"]) == 1
    assert len(rep["near_cross_split"]) == 2  # c, a ve b'ye çok benzer; d hiçbirine benzemez


def test_test_vs_real_images_is_allowed_but_train_vs_real_is_not():
    allowed = {frozenset({"test", "extra1:real"})}
    s = _unit(1, 2, 3)
    ok = [("test", "t.jpg", "m1", s), ("extra1:real", "r.jpg", "m1", s)]
    rep = find_cross_split_leaks(ok, 0.8, allowed)
    assert rep["leak_free"] and len(rep["allowed_cross_split"]) == 1
    bad = [("train", "a.jpg", "m1", s), ("extra1:real", "r.jpg", "m1", s)]
    assert not find_cross_split_leaks(bad, 0.8, allowed)["leak_free"]


def test_parse_voc(tmp_path):
    p = tmp_path / "x.xml"
    p.write_text(XML.format(name="patches_1", cls="patches"))
    filename, w, h, objs = parse_voc(p)
    assert (filename, w, h, objs[0].name) == ("patches_1.jpg", 200, 200, "patches")


def test_prepare_script_end_to_end(tmp_path):
    src, out = tmp_path / "neu", tmp_path / "yolo"
    make_fake_neu(src, per_class=10)
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "prepare_neu_det.py"), "--src", str(src), "--out", str(out)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},  # Windows'ta boru çıktısı cp1254 olmasın
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    report = json.loads((out / "split_report.json").read_text(encoding="utf-8"))
    assert report["leakage"]["leak_free"]
    assert report["n_images"] == 60
    n_imgs = sum(len(list((out / "images" / s).iterdir())) for s in ("train", "val", "test"))
    n_lbls = sum(len(list((out / "labels" / s).iterdir())) for s in ("train", "val", "test"))
    assert n_imgs == n_lbls == 60
    label = next((out / "labels" / "train").iterdir()).read_text().split()
    assert len(label) == 5 and 0 <= int(label[0]) < 6
    assert "names:" in (out / "data.yaml").read_text(encoding="utf-8")
