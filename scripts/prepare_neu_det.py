"""NEU-DET'i YOLO biçimine çevirir, sızıntısız bölür ve bölme raporunu yazar.

Kullanım:
    python scripts/prepare_neu_det.py --src data/raw/NEU-DET --out data/neu_det_yolo

--src altındaki tüm .xml dosyaları (Pascal VOC) ve eşleşen görüntüler aranır;
indirilen veri setindeki hazır train/validation ayrımı bilerek yok sayılır.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2  # noqa: E402

from visqc.classes import NEU_CLASSES  # noqa: E402
from visqc.config import resolve_path  # noqa: E402
from visqc.dataset import (  # noqa: E402
    DEFAULT_NEAR_DUP,
    SPLITS,
    assign_groups,
    class_index,
    collect_samples,
    find_cross_split_leaks,
    group_stratified_split,
    voc_box_to_yolo,
)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="İndirilen NEU-DET klasörü")
    ap.add_argument("--out", default="data/neu_det_yolo", help="Çıktı klasörü (YOLO biçimi)")
    ap.add_argument("--ratios", default="0.7,0.1,0.2", help="train,val,test oranları")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--near-dup", type=float, default=DEFAULT_NEAR_DUP,
                    help="Benzer kopya için doku korelasyonu eşiği, 0-1 (negatif: kapalı)")
    ap.add_argument("--force", action="store_true", help="Çıktı klasörü varsa sil ve yeniden oluştur")
    args = ap.parse_args()

    near_dup = args.near_dup if args.near_dup >= 0 else None
    src, out = resolve_path(args.src), resolve_path(args.out)
    ratios = tuple(float(x) for x in args.ratios.split(","))
    if out.exists():
        if not args.force:
            print(f"HATA: {out} zaten var. Yeniden oluşturmak için --force verin.")
            return 2
        shutil.rmtree(out)

    print(f"Örnekler toplanıyor: {src}")
    samples, warnings = collect_samples(src)
    for w in warnings:
        print("  uyarı:", w)
    if not samples:
        print("HATA: hiç örnek bulunamadı. --src yolunu kontrol edin.")
        return 1
    print(f"  {len(samples)} görüntü, sınıflar: {dict(Counter(s.label for s in samples))}")

    print("Birebir ve benzer kopyalar gruplanıyor (piksel MD5 + doku korelasyonu)...")
    n_groups = assign_groups(samples, near_dup)
    print(f"  {len(samples)} görüntü -> {n_groups} grup ({len(samples) - n_groups} görüntü bir başkasının kopyası sayıldı)")

    group_stratified_split(samples, ratios, args.seed)

    for split in SPLITS:
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)

    manifest_rows = []
    n_boxes = Counter()
    for s in samples:
        w, h = s.width, s.height
        if not w or not h:
            img = cv2.imread(str(s.image))
            h, w = img.shape[:2]
        # Aynı ada sahip iki dosya çakışmasın diye ada sınıf/grup eklenmez; NEU adları zaten benzersizdir.
        dst_img = out / "images" / s.split / s.image.name
        if dst_img.exists():
            dst_img = dst_img.with_name(f"{s.image.stem}__g{s.group}{s.image.suffix}")
        shutil.copy2(s.image, dst_img)
        lines = []
        for o in s.objects:
            cx, cy, bw, bh = voc_box_to_yolo(o, w, h)
            if bw <= 0 or bh <= 0:
                continue
            lines.append(f"{class_index(o.name)} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
            n_boxes[(s.split, o.name)] += 1
        (out / "labels" / s.split / f"{dst_img.stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        manifest_rows.append(
            {
                "file": dst_img.relative_to(out).as_posix(),
                "source": str(s.image),
                "class": s.label,
                "split": s.split,
                "group": s.group,
                "pixel_md5": s.md5,
                "n_boxes": len(lines),
            }
        )

    with open(out / "split_manifest.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(manifest_rows[0]))
        wr.writeheader()
        wr.writerows(manifest_rows)

    data_yaml = out / "data.yaml"
    data_yaml.write_text(
        f"path: {out.as_posix()}\n"
        "train: images/train\nval: images/val\ntest: images/test\n"
        f"nc: {len(NEU_CLASSES)}\n"
        "names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(NEU_CLASSES)),
        encoding="utf-8",
    )

    # Bölme sonrası bağımsız sızıntı denetimi
    items = [(s.split, str(s.image), s.md5, s.sig) for s in samples]
    leak = find_cross_split_leaks(items, near_dup)
    groups_multi = Counter(s.group for s in samples)
    dup_groups = [
        sorted(s.image.name for s in samples if s.group == g) for g, n in groups_multi.items() if n > 1
    ]

    table = {split: {c: 0 for c in NEU_CLASSES} for split in SPLITS}
    for s in samples:
        table[s.split][s.label] += 1
    report = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "source": str(src),
        "seed": args.seed,
        "ratios": dict(zip(SPLITS, ratios)),
        "near_dup_method": "piksel MD5 + doku korelasyonu (100x100, Gauss sigma=4 ile aydınlatma eğimi atılır)",
        "near_dup_threshold": near_dup,
        "n_images": len(samples),
        "n_groups": n_groups,
        "duplicate_groups": dup_groups,
        "images_per_split_and_class": table,
        "boxes_per_split_and_class": {
            split: {c: n_boxes[(split, c)] for c in NEU_CLASSES} for split in SPLITS
        },
        "leakage": leak,
        "warnings": warnings,
    }
    (out / "split_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\nBölüm başına görüntü sayısı:")
    print(f"  {'sınıf':<18}" + "".join(f"{s:>8}" for s in SPLITS))
    for c in NEU_CLASSES:
        print(f"  {c:<18}" + "".join(f"{table[s][c]:>8}" for s in SPLITS))
    print(f"  {'TOPLAM':<18}" + "".join(f"{sum(table[s].values()):>8}" for s in SPLITS))
    status = "YOK" if leak["leak_free"] else f"VAR (birebir {len(leak['exact_cross_split'])}, benzer {len(leak['near_cross_split'])})"
    print(f"\nBölümler arası sızıntı: {status}")
    print(f"data.yaml        : {data_yaml}")
    print(f"bölme raporu     : {out / 'split_report.json'}")
    print(f"dosya listesi    : {out / 'split_manifest.csv'}")
    return 0 if leak["leak_free"] else 1


if __name__ == "__main__":
    sys.exit(main())
