"""NEU-DET (Pascal VOC XML) -> YOLO dönüşümü, sızıntıya karşı gruplu bölme ve sızıntı denetimi.

Veri ayrım protokolü (docs/veri_ayrim_protokolu.md):
  1. Tüm görüntüler tek havuzda toplanır (indirilen hazır train/validation ayrımı kullanılmaz).
  2. Birebir aynı (piksel MD5) ve neredeyse aynı (doku korelasyonu >= eşik) görüntüler
     aynı gruba alınır; bir grup asla iki farklı bölüme düşmez.
  3. Gruplar sınıf bazında katmanlı olarak sabit tohumla %70 / %10 / %20 bölünür.
  4. Bölme sonrası bölümler arası sızıntı ayrıca denetlenir ve raporlanır.
"""

from __future__ import annotations

import random
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path

import numpy as np

from .camera import IMAGE_EXTS
from .classes import NEU_CLASSES, class_from_filename, normalize_class
from .hashing import detail_signature, pixel_md5, similar_pairs

SPLITS = ("train", "val", "test")
DEFAULT_NEAR_DUP = 0.80  # doku korelasyonu; NEU-DET'te farklı görüntüler < 0,67, birebir kopya = 1,0


@dataclass
class VocObject:
    name: str
    xmin: float
    ymin: float
    xmax: float
    ymax: float


@dataclass
class Sample:
    image: Path
    xml: Path
    width: int
    height: int
    objects: list[VocObject]
    label: str = ""          # görüntünün ana sınıfı (katmanlama için)
    md5: str = ""
    sig: np.ndarray | None = None  # doku imzası (hashing.detail_signature)
    group: int = -1
    split: str = ""
    extra: dict = field(default_factory=dict)


def parse_voc(xml_path: str | Path) -> tuple[str, int, int, list[VocObject]]:
    root = ET.parse(xml_path).getroot()
    filename = (root.findtext("filename") or "").strip()
    size = root.find("size")
    w = int(float(size.findtext("width", "0"))) if size is not None else 0
    h = int(float(size.findtext("height", "0"))) if size is not None else 0
    objs = []
    for o in root.findall("object"):
        bb = o.find("bndbox")
        objs.append(
            VocObject(
                name=normalize_class(o.findtext("name", "")),
                xmin=float(bb.findtext("xmin")),
                ymin=float(bb.findtext("ymin")),
                xmax=float(bb.findtext("xmax")),
                ymax=float(bb.findtext("ymax")),
            )
        )
    return filename, w, h, objs


def voc_box_to_yolo(o: VocObject, w: int, h: int) -> tuple[float, float, float, float]:
    """VOC piksel kutusunu YOLO (cx, cy, bw, bh) normalize biçimine çevirir; taşan kutuları kırpar."""
    x1, x2 = sorted((max(0.0, min(o.xmin, w)), max(0.0, min(o.xmax, w))))
    y1, y2 = sorted((max(0.0, min(o.ymin, h)), max(0.0, min(o.ymax, h))))
    return ((x1 + x2) / 2 / w, (y1 + y2) / 2 / h, (x2 - x1) / w, (y2 - y1) / h)


def _common_prefix_len(a: Path, b: Path) -> int:
    n = 0
    for x, y in zip(a.parts, b.parts):
        if x != y:
            break
        n += 1
    return n


def collect_samples(src: str | Path) -> tuple[list[Sample], list[str]]:
    """Kaynak klasördeki tüm XML'leri eşleşen görüntüleriyle toplar."""
    src = Path(src)
    images_by_stem: dict[str, list[Path]] = defaultdict(list)
    for p in src.rglob("*"):
        if p.suffix.lower() in IMAGE_EXTS:
            images_by_stem[p.stem].append(p)

    samples, warnings = [], []
    for xml in sorted(src.rglob("*.xml")):
        try:
            filename, w, h, objs = parse_voc(xml)
        except Exception as e:  # bozuk XML
            warnings.append(f"{xml}: okunamadı ({e})")
            continue
        stem = Path(filename).stem if filename else xml.stem
        cands = images_by_stem.get(stem) or images_by_stem.get(xml.stem) or []
        if not cands:
            warnings.append(f"{xml}: görüntü bulunamadı")
            continue
        image = max(cands, key=lambda p: _common_prefix_len(p, xml))
        if not objs:
            warnings.append(f"{xml}: hiç kutu yok, atlandı")
            continue
        try:
            label = class_from_filename(stem)
        except ValueError:
            label = Counter(o.name for o in objs).most_common(1)[0][0]
        samples.append(Sample(image=image, xml=xml, width=w, height=h, objects=objs, label=label))
    return samples, warnings


class _UnionFind:
    def __init__(self, n: int):
        self.p = list(range(n))

    def find(self, i: int) -> int:
        while self.p[i] != i:
            self.p[i] = self.p[self.p[i]]
            i = self.p[i]
        return i

    def union(self, a: int, b: int) -> None:
        self.p[self.find(a)] = self.find(b)


def assign_groups(samples: list[Sample], near_dup_threshold: float | None = DEFAULT_NEAR_DUP) -> int:
    """Aynı / çok benzer görüntüleri gruplar. Grup sayısını döndürür.

    near_dup_threshold: doku imzası korelasyon eşiği (0-1); None ise yalnızca birebir kopya aranır.
    """
    for s in samples:
        if not s.md5:
            s.md5 = pixel_md5(s.image)
            s.sig = detail_signature(s.image)
    uf = _UnionFind(len(samples))
    by_md5: dict[str, int] = {}
    for i, s in enumerate(samples):
        if s.md5 in by_md5:
            uf.union(i, by_md5[s.md5])
        else:
            by_md5[s.md5] = i
    if near_dup_threshold is not None:
        for i, j, _ in similar_pairs([s.sig for s in samples], near_dup_threshold):
            uf.union(i, j)
    roots: dict[int, int] = {}
    for i, s in enumerate(samples):
        s.group = roots.setdefault(uf.find(i), len(roots))
    return len(roots)


def group_stratified_split(
    samples: list[Sample],
    ratios: tuple[float, float, float] = (0.7, 0.1, 0.2),
    seed: int = 42,
) -> None:
    """Grupları sınıf bazında karıştırıp oranlara göre train/val/test'e atar (yerinde)."""
    if abs(sum(ratios) - 1.0) > 1e-6:
        raise ValueError("Oranların toplamı 1 olmalı")
    groups: dict[int, list[Sample]] = defaultdict(list)
    for s in samples:
        groups[s.group].append(s)

    by_class: dict[str, list[int]] = defaultdict(list)
    for gid, members in groups.items():
        label = Counter(m.label for m in members).most_common(1)[0][0]
        by_class[label].append(gid)

    rng = random.Random(seed)
    for label in sorted(by_class):
        gids = sorted(by_class[label])
        rng.shuffle(gids)
        total = sum(len(groups[g]) for g in gids)
        targets = [ratios[0] * total, (ratios[0] + ratios[1]) * total]
        filled = 0
        for g in gids:
            # Grubun ortası hangi dilime düşüyorsa oraya atanır.
            mid = filled + len(groups[g]) / 2
            split = "train" if mid < targets[0] else "val" if mid < targets[1] else "test"
            for m in groups[g]:
                m.split = split
            filled += len(groups[g])


def find_cross_split_leaks(
    items: list[tuple[str, str, str, np.ndarray]],
    near_dup_threshold: float | None = DEFAULT_NEAR_DUP,
    allowed_pairs: set[frozenset[str]] | None = None,
) -> dict:
    """items: (split, path, md5, doku imzası). Farklı bölümler arasındaki birebir ve benzer kopyaları bulur.

    allowed_pairs: sızıntı sayılmayan bölüm çiftleri. Ör. test bölümünden basılan temsilî numunelerin
    fotoğrafları (gerçek görüntü klasörü) test bölümüyle eşleşebilir; bu eşleşmeler ayrı listelenir.
    """
    allowed_pairs = allowed_pairs or set()

    def leaking(splits: set[str]) -> bool:
        return any(frozenset(p) not in allowed_pairs for p in combinations(sorted(splits), 2))

    exact, near, allowed = [], [], []
    by_md5: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for split, path, md5, _ in items:
        by_md5[md5].append((split, path))
    for md5, members in by_md5.items():
        splits = {s for s, _ in members}
        if len(splits) > 1:
            (exact if leaking(splits) else allowed).append({"md5": md5, "files": members})
    if near_dup_threshold is not None:
        for i, j, sim in similar_pairs([it[3] for it in items], near_dup_threshold):
            a, b = items[i], items[j]
            if a[0] != b[0] and a[2] != b[2]:  # birebir kopyalar yukarıda sayıldı
                entry = {"a": [a[0], a[1]], "b": [b[0], b[1]], "similarity": sim}
                (near if leaking({a[0], b[0]}) else allowed).append(entry)
    return {
        "n_images": len(items),
        "per_split": dict(Counter(i[0] for i in items)),
        "near_dup_threshold": near_dup_threshold,
        "exact_cross_split": exact,
        "near_cross_split": near,
        "allowed_cross_split": allowed,
        "leak_free": not exact and not near,
    }


def class_index(name: str) -> int:
    return NEU_CLASSES.index(name)
