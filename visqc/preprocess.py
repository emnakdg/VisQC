"""Model öncesi ön işleme: kart bölgesini bul, kırp, gri tona çevir, hafif yumuşat.

Neden (19.12.2026, deneme kartları): Model aynı kartların dijital hallerinde hatalıların üçünü de
bulurken basılı kartın kamera görüntüsünde hiçbirini bulamadı. Lazer yazıcının gri tonları nokta
deseniyle (yarım ton) basması ve telefonun görüntüyü keskinleştirmesi, eğitimde hiç görülmemiş ince
bir doku ekliyor. Hafif Gauss yumuşatması bu deseni bastırır. Kartın görüntü bölümüne kırpmak da
etiket yazısını ve fonu modelden uzak tutar.

Ayarlar ``preprocess`` bölümündedir; değerler yalnızca deneme (kalibrasyon) kartlarında seçilir,
asıl S2/S5 kartlarında değiştirilmez.

Kart bulma: fon, karenin kenar şeridinden ölçülür (ortanca). Kartın görüntü bölümü fondan belirgin
koyu olduğu için ``dark_ratio`` × fon parlaklığından koyu pikseller alınır; ışık değişse de oran
korunduğu için eşik ışığa göre kendini ayarlar. En büyük koyu bölgenin dikdörtgeni içeri doğru
``margin`` kadar daraltılır (kart kenarı ve hafif eğiklik dışarıda kalsın). Beyaz etiket şeridi
fondan açık olduğu için zaten bölgeye girmez.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, replace

import cv2
import numpy as np

from .decision import Detection


@dataclass
class Preprocessor:
    enabled: bool = False
    card_crop: bool = True
    dark_ratio: float = 0.8
    margin: float = 0.03
    min_area_ratio: float = 0.08
    gray: bool = True
    blur_sigma: float = 0.0

    @classmethod
    def from_config(cls, cfg: dict | None) -> "Preprocessor":
        cfg = cfg or {}
        fields = cls.__dataclass_fields__
        return cls(**{k: v for k, v in cfg.items() if k in fields})

    def find_card(self, frame: np.ndarray) -> tuple[int, int, int, int] | None:
        """Kartın görüntü bölümünü (x, y, w, h) olarak döndürür; bulunamazsa None."""
        g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        h, w = g.shape
        b = max(4, min(h, w) // 40)
        border = np.concatenate([g[:b].ravel(), g[-b:].ravel(), g[:, :b].ravel(), g[:, -b:].ravel()])
        bg = float(np.median(border))
        blur = cv2.GaussianBlur(g, (0, 0), max(2.0, min(h, w) / 150))
        mask = (blur < bg * self.dark_ratio).astype(np.uint8) * 255
        k = max(3, min(h, w) // 40)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None
        c = max(contours, key=cv2.contourArea)
        if cv2.contourArea(c) < self.min_area_ratio * h * w:
            return None
        x, y, bw, bh = cv2.boundingRect(c)
        mx, my = int(round(bw * self.margin)), int(round(bh * self.margin))
        x, y, bw, bh = x + mx, y + my, bw - 2 * mx, bh - 2 * my
        if bw < 16 or bh < 16:
            return None
        return x, y, bw, bh

    def apply(self, frame: np.ndarray) -> tuple[np.ndarray, tuple[int, int], bool | None]:
        """(modele gidecek görüntü, kırpma ofseti, kart bulundu mu) döndürür.

        Kart bulunamazsa tüm kare kullanılır (found=False); ön işleme kapalıysa found=None.
        """
        if not self.enabled:
            return frame, (0, 0), None
        img, off, found = frame, (0, 0), None
        if self.card_crop:
            box = self.find_card(frame)
            found = box is not None
            if box is not None:
                x, y, w, h = box
                img, off = frame[y : y + h, x : x + w], (x, y)
        if self.gray:
            g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
            if self.blur_sigma > 0:
                g = cv2.GaussianBlur(g, (0, 0), self.blur_sigma)
            img = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
        elif self.blur_sigma > 0:
            img = cv2.GaussianBlur(img, (0, 0), self.blur_sigma)
        return img, off, found


def shift(dets: list[Detection], off: tuple[int, int]) -> list[Detection]:
    """Kırpılmış görüntüdeki kutuları özgün kare koordinatlarına taşır."""
    if off == (0, 0):
        return dets
    dx, dy = off
    return [replace(d, xyxy=(d.xyxy[0] + dx, d.xyxy[1] + dy, d.xyxy[2] + dx, d.xyxy[3] + dy)) for d in dets]


def predict_frame(det, pre: Preprocessor, frame: np.ndarray) -> tuple[list[Detection], float, bool | None]:
    """Ön işleme + tahmin. Süre ön işlemeyi de içerir (ms). Kutular özgün kare koordinatındadır."""
    t0 = time.perf_counter()
    img, off, found = pre.apply(frame)
    dets, _ = det.predict(img)
    return shift(dets, off), (time.perf_counter() - t0) * 1000.0, found
