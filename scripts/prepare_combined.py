"""NEU-DET eğitim/doğrulama bölümlerine Severstal kırpıntılarını ekleyen birleşik eğitim seti.

- 6 NEU sınıfı aynen kalır; Severstal hataları tek bir 7. sınıftır (severstal_defect). Sağlam kırpıntılar etiketsizdir.
- S7 testindeki ve kart setlerindeki Severstal görüntüleri ile bunlara çok benzeyenler (detay imzası >= eşik) kullanılmaz.
- Eğitim ve doğrulama ayrı kaynak görüntülerden alınır. Test bölümü yalnızca NEU-DET testidir (S1 ile aynı).

    python scripts/prepare_combined.py
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from evaluate_severstal import rle_mask  # noqa: E402
from make_print_cards import CROP, read_used_sources, valid_crop  # noqa: E402

from visqc.classes import NEU_CLASSES, SEVERSTAL_CLASS  # noqa: E402
from visqc.config import resolve_path  # noqa: E402
from visqc.dataset import DEFAULT_NEAR_DUP  # noqa: E402
from visqc.hashing import detail_signature  # noqa: E402

MIN_AREA, MIN_SIDE = 40, 4


def mask_boxes(mask: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Maskedeki ayrık hata bölgelerinin (x, y, genişlik, yükseklik) kutuları; kırpıntı kenarındaki kırıntılar atılır."""
    _, _, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    return [tuple(int(v) for v in s[:4]) for s in st[1:] if s[4] >= MIN_AREA and min(s[2], s[3]) >= MIN_SIDE]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--severstal", default="data/severstal")
    ap.add_argument("--neu", default="data/neu_det_yolo")
    ap.add_argument("--out", default="data/neu_severstal")
    ap.add_argument("--train", type=int, default=1500, help="Her etiketten eğitim kırpıntısı")
    ap.add_argument("--val", type=int, default=200, help="Her etiketten doğrulama kırpıntısı")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--holdout", default="reports/S7_severstal_neu_v8s_640_predictions.csv")
    ap.add_argument("--cards", nargs="*", default=["print_cards/kart_listesi.csv", "print_cards_on_kontrol/kart_listesi.csv"])
    a = ap.parse_args()
    root, neu, out = resolve_path(a.severstal), resolve_path(a.neu), resolve_path(a.out)
    rng = random.Random(a.seed)

    ann = defaultdict(list)
    with open(root / "train.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            ann[r["ImageId"]].append(r["EncodedPixels"])
    with open(resolve_path(a.holdout), encoding="utf-8") as f:
        hold = {r["name"] for r in csv.DictReader(f) if r["label"] != "NEU"}
    hold |= {s.split(":", 1)[1] for s in read_used_sources(a.cards) if s.startswith("severstal:")}
    read = lambda n: cv2.imread(str(root / "train_images" / n), cv2.IMREAD_GRAYSCALE)  # noqa: E731
    hold_sig = np.stack([detail_signature(read(n)) for n in sorted(hold)])

    names = [n for n in sorted(p.name for p in (root / "train_images").glob("*.jpg")) if n not in hold]
    if out.exists():
        shutil.rmtree(out)
    for s in ("train", "val", "test"):
        (out / "images" / s).mkdir(parents=True)
        (out / "labels" / s).mkdir(parents=True)
        for k, ext in (("images", "*"), ("labels", "*.txt")):
            for p in (neu / k / s).glob(ext):
                shutil.copy2(p, out / k / s / p.name)

    manifest, near, all_sig = [], 0, []
    for label in ("OK", "NOK"):
        pool = [n for n in names if (n in ann) == (label == "NOK")]
        rng.shuffle(pool)
        need = [("val", a.val), ("train", a.train)]
        it = iter(pool)
        for split, n in need:
            got = 0
            while got < n:
                name = next(it)
                img = read(name)
                sig = detail_signature(img)
                other_sig = [s for sp, s in all_sig if sp != split]  # diğer bölüm
                if float((hold_sig @ sig).max()) >= DEFAULT_NEAR_DUP or (other_sig and float((np.stack(other_sig) @ sig).max()) >= DEFAULT_NEAR_DUP):
                    near += 1
                    continue
                h, w = img.shape
                mask = np.zeros((h, w), np.uint8)
                for r in ann.get(name, []):
                    mask |= rle_mask(r, h, w)
                cols = np.flatnonzero(mask.any(axis=0))
                for _ in range(20):
                    x = (rng.randrange(0, w - CROP + 1) if label == "OK" else
                         int(np.clip(rng.choice(list(cols)) - rng.randrange(CROP // 4, 3 * CROP // 4), 0, w - CROP)))
                    crop = img[:CROP, x : x + CROP]
                    boxes = mask_boxes(mask[:CROP, x : x + CROP])
                    if valid_crop(crop) and bool(boxes) == (label == "NOK"):
                        break
                else:
                    continue
                stem = f"severstal_{label}_{Path(name).stem}"
                cv2.imwrite(str(out / "images" / split / f"{stem}.png"), crop)
                (out / "labels" / split / f"{stem}.txt").write_text("".join(
                    f"{len(NEU_CLASSES)} {(bx + bw / 2) / CROP:.6f} {(by + bh / 2) / CROP:.6f} {bw / CROP:.6f} {bh / CROP:.6f}\n"
                    for bx, by, bw, bh in boxes))
                manifest.append(dict(file=f"images/{split}/{stem}.png", source=name, x=x, split=split, label=label, n_boxes=len(boxes)))
                all_sig.append((split, sig))
                got += 1
    by = {s: {m["source"] for m in manifest if m["split"] == s} for s in ("train", "val")}
    assert not (by["train"] | by["val"]) & hold and not by["train"] & by["val"], "Sızıntı!"
    with open(out / "severstal_manifest.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(manifest[0]))
        wr.writeheader()
        wr.writerows(manifest)
    cls = [*NEU_CLASSES, SEVERSTAL_CLASS]
    (out / "data.yaml").write_text(f"path: {out.as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\nnc: {len(cls)}\nnames:\n"
                                   + "".join(f"  {i}: {c}\n" for i, c in enumerate(cls)), encoding="utf-8")
    rep = {"seed": a.seed, "holdout_images": len(hold), "near_dup_removed": near, "near_dup_threshold": DEFAULT_NEAR_DUP,
           "images": {s: len(list((out / "images" / s).iterdir())) for s in ("train", "val", "test")},
           "severstal_boxes": {s: sum(m["n_boxes"] for m in manifest if m["split"] == s) for s in ("train", "val")}}
    (out / "report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(json.dumps(rep, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
