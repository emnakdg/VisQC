"""Kare bazındaki tespitleri parça bazında tek bir KABUL/RED kararına çevirir.

Hocanın revizyonu: kare başına değil, parça başına tek kayıt. Bir parça için
N kare toplanır; en az `min_defect_frames` karede `defect_conf` üzerinde hata
görülürse parça RED (NOK), aksi halde KABUL (OK) olur.
"""

from __future__ import annotations

from dataclasses import dataclass, field

OK = "OK"
NOK = "NOK"


@dataclass(frozen=True)
class Detection:
    cls_id: int
    cls_name: str
    conf: float
    xyxy: tuple[float, float, float, float]


@dataclass
class PartResult:
    verdict: str
    n_frames: int
    n_defect_frames: int
    max_conf: float
    # sınıf adı -> o sınıf için görülen en yüksek güven
    defects: dict[str, float] = field(default_factory=dict)
    # en güçlü hatanın görüldüğü karenin sırası (görsel kaydı için)
    best_frame_index: int = 0


def defects_in_frame(dets: list[Detection], defect_conf: float) -> list[Detection]:
    return [d for d in dets if d.conf >= defect_conf]


def aggregate_part(
    frames: list[list[Detection]],
    defect_conf: float,
    min_defect_frames: int,
) -> PartResult:
    """Bir parçaya ait karelerin tespitlerinden parça kararını üretir."""
    if not frames:
        raise ValueError("Parça kararı için en az bir kare gerekir")

    # Kare sayısı eşikten azsa (ör. tek görüntü testi) eşik kare sayısına iner.
    needed = max(1, min(min_defect_frames, len(frames)))

    n_defect_frames = 0
    defects: dict[str, float] = {}
    max_conf = 0.0
    best_idx = len(frames) // 2  # hata yoksa ortadaki kare saklanır

    for i, dets in enumerate(frames):
        hits = defects_in_frame(dets, defect_conf)
        if hits:
            n_defect_frames += 1
        for d in hits:
            defects[d.cls_name] = max(defects.get(d.cls_name, 0.0), d.conf)
            if d.conf > max_conf:
                max_conf = d.conf
                best_idx = i

    verdict = NOK if n_defect_frames >= needed else OK
    if verdict == OK:
        # KABUL edilen parçada tek karelik gürültü hata gibi raporlanmasın.
        defects = {}
    return PartResult(
        verdict=verdict,
        n_frames=len(frames),
        n_defect_frames=n_defect_frames,
        max_conf=round(max_conf, 4),
        defects={k: round(v, 4) for k, v in sorted(defects.items())},
        best_frame_index=best_idx,
    )
