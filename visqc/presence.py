"""Kamera alanına parça girip çıkmasını arka plan farkıyla algılar.

Durumlar:
  EMPTY   : alan boş, arka plan yavaşça güncellenir
  PRESENT : parça alanda ve muayene edildi; parça çıkana kadar yeni muayene yok

`update()` olay döndürür:
  "part_ready" : parça alana girdi ve `stable_frames` boyunca durgun kaldı -> muayene başlat
  "part_left"  : parça `empty_frames` boyunca görünmedi -> yeni parçaya hazır
Böylece aynı parça kamera önünde beklerken ikinci kez kaydedilmez.
"""

from __future__ import annotations

import cv2
import numpy as np

EMPTY = "EMPTY"
PRESENT = "PRESENT"


class PartPresenceTracker:
    def __init__(
        self,
        downscale: int = 160,
        diff_threshold: float = 25,
        min_changed_ratio: float = 0.03,
        max_motion_ratio: float = 0.01,
        stable_frames: int = 5,
        empty_frames: int = 10,
        bg_learning_rate: float = 0.02,
    ):
        self.downscale = downscale
        self.diff_threshold = diff_threshold
        self.min_changed_ratio = min_changed_ratio
        self.max_motion_ratio = max_motion_ratio
        self.stable_frames = stable_frames
        self.empty_frames = empty_frames
        self.bg_learning_rate = bg_learning_rate

        self.state = EMPTY
        self.background: np.ndarray | None = None
        self._prev: np.ndarray | None = None
        self._stable_count = 0
        self._empty_count = 0
        self.last_changed_ratio = 0.0
        self.last_motion_ratio = 0.0

    @classmethod
    def from_config(cls, cfg: dict) -> "PartPresenceTracker":
        return cls(**cfg)

    def _prep(self, frame: np.ndarray) -> np.ndarray:
        gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        if w > self.downscale:
            new_h = max(1, int(h * self.downscale / w))
            gray = cv2.resize(gray, (self.downscale, new_h), interpolation=cv2.INTER_AREA)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        return gray.astype(np.float32)

    def _ratio(self, a: np.ndarray, b: np.ndarray) -> float:
        return float(np.mean(np.abs(a - b) > self.diff_threshold))

    def set_background(self, frame: np.ndarray) -> None:
        """Boş sahneyi arka plan olarak kaydeder (canlı uygulamada 'b' tuşu)."""
        self.background = self._prep(frame)
        self._prev = self.background.copy()
        self.state = EMPTY
        self._stable_count = 0
        self._empty_count = 0

    def update(self, frame: np.ndarray) -> str | None:
        cur = self._prep(frame)
        if self.background is None:
            self.background = cur.copy()
            self._prev = cur
            return None

        changed = self._ratio(cur, self.background)
        motion = self._ratio(cur, self._prev)
        self._prev = cur
        self.last_changed_ratio = changed
        self.last_motion_ratio = motion
        present = changed >= self.min_changed_ratio

        if self.state == EMPTY:
            if present and motion <= self.max_motion_ratio:
                self._stable_count += 1
                if self._stable_count >= self.stable_frames:
                    self.state = PRESENT
                    self._stable_count = 0
                    self._empty_count = 0
                    return "part_ready"
            else:
                self._stable_count = 0
                if not present:
                    # Işık değişimlerine uyum için boş sahnede yavaş güncelleme
                    cv2.accumulateWeighted(cur, self.background, self.bg_learning_rate)
            return None

        # PRESENT
        if present:
            self._empty_count = 0
            return None
        self._empty_count += 1
        if self._empty_count >= self.empty_frames:
            self.state = EMPTY
            self._empty_count = 0
            return "part_left"
        return None
