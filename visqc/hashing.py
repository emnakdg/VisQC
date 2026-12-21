"""Veri sızıntısı kontrolü için birebir kopya (piksel MD5) ve benzer kopya (doku imzası) ölçüleri.

Not (10.12.2026): İlk sürümde benzer kopya için 8x8 dHash kullanıldı. NEU-DET'te bu yöntem,
aydınlatma eğimi aynı olan farklı görüntülere aynı özeti verdi ve zincirleme birleşmeyle
4 sınıftan 217 görüntülük sahte bir "kopya grubu" oluştu. Bu nedenle düşük frekanslı
aydınlatma bileşeni atılarak yalnızca doku ayrıntısı karşılaştırılır (normalize korelasyon).
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import cv2
import numpy as np

SIGNATURE_SIZE = 100   # karşılaştırma çözünürlüğü (piksel)
SIGNATURE_SIGMA = 4.0  # atılan aydınlatma bileşeninin Gauss yarıçapı


def file_md5(path: str | Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_gray(image: np.ndarray | str | Path) -> np.ndarray:
    if isinstance(image, np.ndarray):
        return image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    img = cv2.imread(str(image), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Görüntü okunamadı: {image}")
    return img


def pixel_md5(path: str | Path) -> str:
    """Dosya biçiminden bağımsız olarak piksel içeriğinin özeti (aynı görüntü farklı kaydedilmişse yakalar)."""
    img = _read_gray(path)
    return hashlib.md5(img.tobytes() + str(img.shape).encode()).hexdigest()


def detail_signature(image: np.ndarray | str | Path) -> np.ndarray:
    """Aydınlatma eğiminden arındırılmış, birim uzunluklu doku imzası.

    İki imzanın iç çarpımı normalize korelasyondur: birebir/yeniden kaydedilmiş kopyada ≈ 1,
    farklı görüntülerde ≈ 0.
    """
    img = cv2.resize(_read_gray(image), (SIGNATURE_SIZE, SIGNATURE_SIZE), interpolation=cv2.INTER_AREA)
    img = img.astype(np.float32)
    detail = (img - cv2.GaussianBlur(img, (0, 0), SIGNATURE_SIGMA)).ravel()
    detail -= detail.mean()
    norm = float(np.linalg.norm(detail))
    return detail / norm if norm > 0 else detail


def similar_pairs(signatures: list[np.ndarray], threshold: float) -> list[tuple[int, int, float]]:
    """Korelasyonu eşik değerine eşit ya da büyük olan (i < j) çiftleri döndürür."""
    if len(signatures) < 2:
        return []
    x = np.stack(signatures).astype(np.float32)
    sim = np.triu(x @ x.T, k=1)
    return [(int(i), int(j), round(float(sim[i, j]), 4)) for i, j in np.argwhere(sim >= threshold)]
