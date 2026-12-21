"""YOLO modelini saran tespit sınıfı ve görselleştirme yardımcıları.

Ultralytics içeri aktarımı tembel yapılır; böylece model gerektirmeyen
testler ve betikler PyTorch kurulu olmadan da çalışır.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import cv2
import numpy as np

from .classes import TR_NAMES
from .decision import NOK, Detection


def force_cpu_only() -> None:
    """GPU'yu tamamen gizler. torch içeri aktarılmadan ÖNCE çağrılmalıdır.

    Boş değer ("") Windows'ta GPU'yu gizlemiyor (torch.cuda.is_available() True kalıyordu,
    19.12.2026'da fark edildi); geçersiz kimlik "-1" gizliyor.
    """
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"


class Detector:
    def __init__(
        self,
        weights: str | Path,
        device: str | int = "cpu",
        imgsz: int = 640,
        conf: float = 0.25,
        iou: float = 0.5,
    ):
        from ultralytics import YOLO  # tembel içeri aktarım

        if not Path(weights).exists():
            raise FileNotFoundError(
                f"Model dosyası bulunamadı: {weights}\n"
                "Önce scripts/train.py ile model eğitin ya da configs/default.yaml "
                "içindeki model.weights yolunu düzeltin."
            )
        self.weights = str(weights)
        self.model = YOLO(self.weights)
        self.names: dict[int, str] = self.model.names
        self.device = device
        self.imgsz = imgsz
        self.conf = conf
        self.iou = iou

    @classmethod
    def from_config(cls, model_cfg: dict, weights: str | Path | None = None) -> "Detector":
        return cls(
            weights=weights or model_cfg["weights"],
            device=model_cfg.get("device", "cpu"),
            imgsz=model_cfg.get("imgsz", 640),
            conf=model_cfg.get("conf", 0.25),
            iou=model_cfg.get("iou", 0.5),
        )

    @property
    def model_name(self) -> str:
        return f"{Path(self.weights).stem}@{self.imgsz}"

    def predict(self, frame_bgr: np.ndarray) -> tuple[list[Detection], float]:
        """Tespitleri ve uçtan uca (ön işleme + çıkarım + son işleme) süreyi ms olarak döndürür."""
        t0 = time.perf_counter()
        res = self.model.predict(
            frame_bgr,
            imgsz=self.imgsz,
            conf=self.conf,
            iou=self.iou,
            device=self.device,
            verbose=False,
        )[0]
        dets: list[Detection] = []
        if res.boxes is not None and len(res.boxes):
            xyxy = res.boxes.xyxy.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()
            clss = res.boxes.cls.cpu().numpy().astype(int)
            for box, c, k in zip(xyxy, confs, clss):
                dets.append(
                    Detection(
                        cls_id=int(k),
                        cls_name=self.names[int(k)],
                        conf=float(c),
                        xyxy=tuple(float(v) for v in box),
                    )
                )
        return dets, (time.perf_counter() - t0) * 1000.0

    def warmup(self, shape: tuple[int, int] = (480, 640), n: int = 3) -> None:
        dummy = np.zeros((*shape, 3), dtype=np.uint8)
        for _ in range(n):
            self.predict(dummy)


def draw_detections(
    frame: np.ndarray,
    dets: list[Detection],
    defect_conf: float,
) -> np.ndarray:
    """Kutuları çizer: eşik üstü kırmızı, eşik altı sarı (yalnızca bilgi)."""
    out = frame.copy()
    for d in dets:
        x1, y1, x2, y2 = (int(v) for v in d.xyxy)
        color = (0, 0, 255) if d.conf >= defect_conf else (0, 200, 255)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        label = f"{TR_NAMES.get(d.cls_name, d.cls_name)} {d.conf:.2f}"
        # OpenCV yazı tipi Türkçe karakter desteklemez; ASCII'ye çeviriyoruz.
        label = label.translate(str.maketrans("çğıöşüÇĞİÖŞÜ", "cgiosuCGIOSU"))
        cv2.putText(out, label, (x1, max(15, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    return out


def draw_verdict(frame: np.ndarray, verdict: str, text: str) -> np.ndarray:
    out = frame.copy()
    color = (0, 0, 220) if verdict == NOK else (0, 170, 0)
    label = "RED" if verdict == NOK else "KABUL"
    cv2.rectangle(out, (0, 0), (out.shape[1], 40), color, -1)
    cv2.putText(out, f"{label}  {text}", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    return out
