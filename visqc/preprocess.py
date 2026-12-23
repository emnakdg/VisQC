"""Model öncesi ön işleme: kart bölgesini bul, kırp, gri tona çevir, hafif yumuşat.

Neden (19.12.2026, deneme kartları): Model aynı kartların dijital hallerinde hatalıların üçünü de
bulurken basılı kartın kamera görüntüsünde hiçbirini bulamadı. Lazer yazıcının gri tonları nokta
deseniyle (yarım ton) basması ve telefonun görüntüyü keskinleştirmesi, eğitimde hiç görülmemiş ince
bir doku ekliyor. Hafif Gauss yumuşatması bu deseni bastırır. Kartın görüntü bölümüne kırpmak da
etiket yazısını ve fonu modelden uzak tutar.

Ayarlar ``preprocess`` bölümündedir; değerler yalnızca deneme (kalibrasyon) kartlarında seçilir,
asıl S2/S5 kartlarında değiştirilmez.

Kart bulma (23.12.2026'da yenilendi) iki ipucunu birleştirir:
1. Ton: Fon, kenar şeridine uydurulan ikinci dereceden yüzeydir (ışık fonda eşit dağılmaz). Fondan
   ``diff_ratio`` oranından fazla farklı, koyu ya da açık, pikseller kart sayılır.
2. Doku: Tonu fona eşit kartlar baskının kum dokusundan bulunur (``detail_min``, ``detail_factor``).
Kenarlar, kartın yarısından çoğunun dolu olduğu satır ve sütunlardır; yamukluk ve gölge kutuyu büyütmez.
Kart görüntüsü kare olduğundan ``square`` açıkken yükseklik genişliğe eşitlenir ve etiket şeridi dışarıda kalır.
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
    diff_ratio: float = 0.10
    detail_min: float = 0.02
    detail_factor: float = 1.6
    square: bool = True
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
        full_h, full_w = g.shape
        g = g.astype(np.float32)
        # Doku tam çözünürlükte, geri kalan işlemler hız için yarım çözünürlükte
        detail = np.abs(g - cv2.GaussianBlur(g, (0, 0), 2))
        h, w = full_h // 2, full_w // 2
        detail = cv2.GaussianBlur(cv2.resize(detail, (w, h), interpolation=cv2.INTER_AREA), (0, 0), 3)
        g = cv2.resize(g, (w, h), interpolation=cv2.INTER_AREA)
        e = max(4, min(h, w) // 40)
        bg = np.maximum(_background(g, e), 1.0)
        blur = cv2.GaussianBlur(g, (0, 0), max(1.0, min(h, w) / 150))
        mask = (np.abs(blur - bg) > self.diff_ratio * bg).astype(np.uint8) * 255
        # İkinci ipucu: tonu fona eşit kartlar baskı dokusundan bulunur (fon düz, kart dokulu)
        rel = detail / bg
        edge = np.concatenate([rel[:e].ravel(), rel[-e:].ravel(), rel[:, :e].ravel(), rel[:, -e:].ravel()])
        mask[rel > max(self.detail_min, self.detail_factor * float(np.percentile(edge, 90)))] = 255
        k = max(3, min(h, w) // 40)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None
        c = max(contours, key=cv2.contourArea)
        # Kartın ortası fonla aynı tonda ise bölge parçalanır (köşe + etiket): kenara değmeyen parçalar birleştirilir
        parts = [c]
        for q in contours:
            qx, qy, qw, qh = cv2.boundingRect(q)
            inside = qx > 1 and qy > 1 and qx + qw < w - 1 and qy + qh < h - 1
            if q is not c and inside and cv2.contourArea(q) > 0.01 * h * w:
                parts.append(q)
        if len(parts) > 1:
            c = cv2.convexHull(np.concatenate(parts))
        if cv2.contourArea(c) < self.min_area_ratio * h * w:
            return None
        x, y, bw, bh = cv2.boundingRect(c)
        # Kart yamuk ya da gölgeliyse dış dikdörtgen büyük çıkar: kenarlar, kartın yarısından çoğunun dolu olduğu yerdir
        region = np.zeros((h, w), np.uint8)
        cv2.drawContours(region, [c], -1, 1, -1)
        cols = np.flatnonzero(region[y : y + bh].mean(0) > 0.5)
        rows = np.flatnonzero(region[:, x : x + bw].mean(1) > 0.5)
        if len(cols) and len(rows):
            x, y, bw, bh = cols[0], rows[0], cols[-1] - cols[0] + 1, rows[-1] - rows[0] + 1
            x, y, bw, bh = int(x), int(y), int(bw), int(bh)
        if self.square:
            bh = min(bw, h - y)
        x, y, bw, bh = 2 * x, 2 * y, 2 * bw, 2 * bh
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


def _background(g: np.ndarray, b: int) -> np.ndarray:
    """Kenar şeridine ikinci dereceden yüzey uydurur; kartın ya da gölgenin değdiği pikseller aykırı sayılıp atılır."""
    h, w = g.shape
    m = np.zeros((h, w), bool)
    m[:b], m[-b:], m[:, :b], m[:, -b:] = True, True, True, True
    ys, xs = np.nonzero(m)
    ys, xs = ys[::5], xs[::5]  # hız için seyreltme
    v = g[ys, xs].astype(np.float64)

    def terms(x, y):
        return np.stack([np.ones_like(x), x, y, x * y, x * x, y * y], -1)

    a = terms(xs / w, ys / h)
    weight = np.ones(len(v))
    for _ in range(12):  # Cauchy ağırlıklı en küçük kareler
        coef = np.linalg.lstsq(a * weight[:, None], v * weight, rcond=None)[0]
        r = v - a @ coef
        scale = max(1.5 * float(np.median(np.abs(r))), 1.0)
        weight = 1.0 / np.sqrt(1.0 + (r / (2.0 * scale)) ** 2)
    x, y = np.arange(w) / w, (np.arange(h) / h)[:, None]
    c = coef
    return (c[0] + c[1] * x + c[2] * y + c[3] * x * y + c[4] * x * x + c[5] * y * y).astype(np.float32)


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
