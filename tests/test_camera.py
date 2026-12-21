import time

import cv2
import numpy as np

from visqc import camera


class FakeCapture:
    """Her read() çağrısında artan numaralı bir kare üreten sahte kamera (~200 FPS)."""

    def __init__(self, *args, n_frames: int = 10_000):
        self.i = 0
        self.n = n_frames

    def isOpened(self):
        return True

    def set(self, *a):
        return True

    def getBackendName(self):
        return "FAKE"

    def get(self, prop):
        return 64

    def read(self):
        time.sleep(0.005)
        if self.i >= self.n:
            return False, None
        self.i += 1
        return True, np.full((4, 4), self.i, dtype=np.int32)

    def release(self):
        pass


def test_threaded_camera_serves_each_frame_once(monkeypatch):
    monkeypatch.setattr(camera.cv2, "VideoCapture", FakeCapture)
    src = camera.FrameSource("0", 64, 64, threaded=True)
    try:
        assert src.threaded
        ids = []
        for _ in range(15):
            frame = src.read()
            ids.append(int(frame[0, 0]))
            time.sleep(0.02)  # model çalışıyormuş gibi: bu sırada kameradan yeni kareler gelir
        assert ids == sorted(ids) and len(set(ids)) == len(ids)  # tekrar yok, sıra korunur
        assert src.dropped > 0  # yavaş tüketicide eski kareler atlanır ve sayılır
        # 1..ids[-1] arasında verilmeyen her kare atlanmış sayılmalı (sonradan gelenler de eklenebilir)
        assert src.dropped >= ids[-1] - len(ids)
    finally:
        src.release()
    assert not src.threaded


def test_threaded_camera_returns_none_when_stream_ends(monkeypatch):
    monkeypatch.setattr(camera.cv2, "VideoCapture", lambda *a: FakeCapture(n_frames=3))
    with camera.FrameSource("0", threaded=True) as src:
        frames = [src.read(timeout=1.0) for _ in range(5)]
    got = [f for f in frames if f is not None]
    assert 1 <= len(got) <= 3 and frames[-1] is None


def test_sequential_mode_unchanged(monkeypatch):
    monkeypatch.setattr(camera.cv2, "VideoCapture", FakeCapture)
    with camera.FrameSource("0", threaded=False) as src:
        assert not src.threaded
        assert [int(src.read()[0, 0]) for _ in range(3)] == [1, 2, 3]
        assert src.dropped == 0


def test_folder_source_not_threaded(tmp_path):
    for k in range(2):
        cv2.imwrite(str(tmp_path / f"{k}.png"), np.zeros((8, 8, 3), np.uint8))
    with camera.FrameSource(str(tmp_path), loop=False) as src:
        assert not src.threaded and src.kind == "folder"
        assert src.read() is not None and src.read() is not None and src.read() is None


class FrameCapture(FakeCapture):
    """1280x720 renkli kare üreten sahte kamera; ortadaki bölge 255, kenarlar 0."""

    def read(self):
        time.sleep(0.005)
        f = np.zeros((720, 1280, 3), dtype=np.uint8)
        f[:, 388:892] = 255
        return True, f


def test_crop_removes_side_bars(monkeypatch):
    monkeypatch.setattr(camera.cv2, "VideoCapture", FrameCapture)
    for threaded in (True, False):
        with camera.FrameSource("0", crop=[388, 0, 504, 720], threaded=threaded) as src:
            f = src.read()
            assert f.shape == (720, 504, 3)
            assert f.min() == 255  # siyah şerit kalmadı


def test_crop_outside_frame_fails_clearly(monkeypatch):
    monkeypatch.setattr(camera.cv2, "VideoCapture", FrameCapture)
    with camera.FrameSource("0", crop=[1000, 0, 504, 720], threaded=False) as src:
        try:
            src.read()
        except RuntimeError as e:
            assert "aşıyor" in str(e)
        else:
            raise AssertionError("taşan kırpma hata vermeliydi")


def test_crop_not_applied_to_folder(tmp_path):
    cv2.imwrite(str(tmp_path / "a.png"), np.zeros((100, 200, 3), dtype=np.uint8))
    with camera.FrameSource(str(tmp_path), loop=False, crop=[0, 0, 50, 50]) as src:
        assert src.read().shape == (100, 200, 3)


def test_invalid_crop_rejected(tmp_path):
    cv2.imwrite(str(tmp_path / "a.png"), np.zeros((10, 10, 3), dtype=np.uint8))
    try:
        camera.FrameSource(str(tmp_path), crop=[0, 0, 0, 10])
    except ValueError:
        pass
    else:
        raise AssertionError("sıfır genişlik reddedilmeliydi")


def test_force_cpu_only_hides_gpu():
    """force_cpu_only() sonrasında torch GPU görmemeli (ayrı süreçte, torch henüz yüklenmeden)."""
    import subprocess
    import sys

    code = ("from visqc.detector import force_cpu_only; force_cpu_only(); "
            "import torch; print(torch.cuda.is_available())")
    from visqc.config import PROJECT_ROOT
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=PROJECT_ROOT, timeout=120)
    assert out.stdout.strip().splitlines()[-1] == "False", out.stdout + out.stderr
