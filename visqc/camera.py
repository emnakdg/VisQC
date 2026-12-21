"""Görüntü kaynağı: USB kamera, video dosyası ya da görüntü klasörü.

Kamerası olmayan grup üyesi de aynı kodu bir görüntü klasörüyle çalıştırabilir.

Canlı kamerada okuma ayrı bir iş parçacığında yapılır (threaded=True): model bir kareyi
işlerken sıradaki kare kameradan okunur. read() her kareyi yalnızca bir kez döndürür;
aynı kare iki kez işlenmez, bu yüzden ölçülen FPS şişirilmez. İşlenemeyen eski kareler
atlanır (en güncel kare işlenir) ve sayısı `dropped` ile raporlanır.

Kırpma (crop=[x, y, w, h]): kameradan gelen her kare, modele, çekime ve kayda gitmeden önce
bu bölgeye kırpılır. Telefon kamerası Windows'a dikey görüntüyü 1280x720 içinde iki yanı
siyah şeritli gönderiyor; şeritler bu ayarla atılır. Klasör kaynağına uygulanmaz
(kaydedilmiş görüntüler zaten kırpılmıştır).
"""

from __future__ import annotations

import sys
import threading
from pathlib import Path

import cv2
import numpy as np

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def list_images(folder: str | Path) -> list[Path]:
    return sorted(p for p in Path(folder).rglob("*") if p.suffix.lower() in IMAGE_EXTS)


class FrameSource:
    def __init__(self, spec: str | int, width: int | None = None, height: int | None = None, loop: bool = True,
                 threaded: bool = True, crop: list[int] | tuple[int, int, int, int] | None = None):
        self.spec = str(spec)
        self.crop = tuple(int(v) for v in crop) if crop else None
        if self.crop is not None and (len(self.crop) != 4 or self.crop[2] <= 0 or self.crop[3] <= 0
                                      or self.crop[0] < 0 or self.crop[1] < 0):
            raise ValueError(f"Geçersiz kırpma alanı {crop}; [x, y, genişlik, yükseklik] olmalı")
        self.loop = loop
        self._cap = None
        self._images: list[Path] = []
        self._i = 0
        self._thread: threading.Thread | None = None
        self._cond = threading.Condition()
        self._latest: np.ndarray | None = None
        self._seq = 0  # kameradan okunan kare sayısı
        self._served = 0  # read() ile verilen son karenin sıra numarası
        self._stopped = False
        self.dropped = 0  # işlenmeden üzerine yazılan kare sayısı
        self.backend = None

        if self.spec.isdigit():
            # Windows'ta önce Media Foundation: DirectShow bazı dizüstü kameralarını 1280x720'de
            # ~10 FPS'e sınırlıyor (YUY2), MSMF aynı kamerada 30 FPS veriyor (ölçüldü 10.12.2026).
            backends = [cv2.CAP_MSMF, cv2.CAP_DSHOW] if sys.platform == "win32" else [cv2.CAP_ANY]
            for backend in backends:
                self._cap = cv2.VideoCapture(int(self.spec), backend)
                if self._cap.isOpened():
                    break
                self._cap.release()
            if not self._cap.isOpened():
                raise RuntimeError(f"Kamera açılamadı: {self.spec}")
            self.backend = self._cap.getBackendName()
            if width and height:
                self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
                self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            self.kind = "camera"
            if threaded:
                self._thread = threading.Thread(target=self._grab_loop, name="camera-reader", daemon=True)
                self._thread.start()
        elif Path(self.spec).is_dir():
            self._images = list_images(self.spec)
            if not self._images:
                raise RuntimeError(f"Klasörde görüntü yok: {self.spec}")
            self.kind = "folder"
        elif Path(self.spec).is_file():
            self._cap = cv2.VideoCapture(self.spec)
            if not self._cap.isOpened():
                raise RuntimeError(f"Video açılamadı: {self.spec}")
            self.kind = "video"
        else:
            raise RuntimeError(f"Kaynak bulunamadı: {self.spec}")

    @property
    def resolution(self) -> tuple[int, int] | None:
        if self._cap is not None:
            return int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        return None

    def _apply_crop(self, frame: np.ndarray | None) -> np.ndarray | None:
        if frame is None or self.crop is None or self.kind == "folder":
            return frame
        x, y, w, h = self.crop
        fh, fw = frame.shape[:2]
        if x + w > fw or y + h > fh:
            raise RuntimeError(f"Kırpma alanı {list(self.crop)} kareyi ({fw}x{fh}) aşıyor; camera.crop ayarını düzeltin")
        return frame[y : y + h, x : x + w]

    @property
    def threaded(self) -> bool:
        return self._thread is not None

    def _grab_loop(self) -> None:
        while not self._stopped:
            ok, frame = self._cap.read()  # OpenCV okuma sırasında GIL'i bırakır
            with self._cond:
                if not ok:
                    self._stopped = True
                else:
                    if self._latest is not None and self._seq > self._served:
                        self.dropped += 1
                    self._latest = frame
                    self._seq += 1
                self._cond.notify_all()

    def read(self, timeout: float = 5.0) -> np.ndarray | None:
        if self._thread is not None:
            with self._cond:
                if not self._cond.wait_for(lambda: self._seq > self._served or self._stopped, timeout):
                    return None
                if self._seq <= self._served:
                    return None
                self._served = self._seq
                return self._apply_crop(self._latest)
        if self.kind == "folder":
            if self._i >= len(self._images):
                if not self.loop:
                    return None
                self._i = 0
            img = cv2.imread(str(self._images[self._i]))
            self._i += 1
            return img
        ok, frame = self._cap.read()
        if not ok and self.kind == "video" and self.loop:
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = self._cap.read()
        return self._apply_crop(frame) if ok else None

    def release(self) -> None:
        if self._thread is not None:
            with self._cond:
                self._stopped = True
                self._cond.notify_all()
            self._thread.join(timeout=2)
            self._thread = None
        if self._cap is not None:
            self._cap.release()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.release()
