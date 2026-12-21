"""Hazır bir YOLO veri klasöründe bölümler arası veri sızıntısını denetler.

Kullanım:
    python scripts/check_leakage.py --data data/neu_det_yolo
    python scripts/check_leakage.py --data data/neu_det_yolo --extra data/real   # gerçek test görüntüleri eğitimde var mı?

Çıkış kodu 0 = sızıntı yok, 1 = sızıntı var.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from visqc.camera import list_images  # noqa: E402
from visqc.config import resolve_path  # noqa: E402
from visqc.dataset import DEFAULT_NEAR_DUP, SPLITS, find_cross_split_leaks  # noqa: E402
from visqc.hashing import detail_signature, pixel_md5  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/neu_det_yolo")
    ap.add_argument("--extra", action="append", default=[], help="Ayrı bir bölüm olarak denetlenecek ek klasör")
    ap.add_argument("--near-dup", type=float, default=DEFAULT_NEAR_DUP, help="Doku korelasyonu eşiği (0-1)")
    ap.add_argument("--out", default=None, help="JSON rapor yolu (varsayılan: <data>/leakage_report.json)")
    args = ap.parse_args()

    data = resolve_path(args.data)
    folders = {s: data / "images" / s for s in SPLITS}
    for i, extra in enumerate(args.extra):
        folders[f"extra{i + 1}:{Path(extra).name}"] = resolve_path(extra)

    items = []
    for split, folder in folders.items():
        if not folder.exists():
            print(f"uyarı: {folder} yok, atlandı")
            continue
        for p in list_images(folder):
            items.append((split, str(p), pixel_md5(p), detail_signature(p)))
    # Protokol: test bölümünden basılan temsilî numuneler gerçek görüntülerde yer alabilir.
    extras = [k for k in folders if k.startswith("extra")]
    allowed = {frozenset({"test", e}) for e in extras}
    report = find_cross_split_leaks(items, args.near_dup, allowed)

    out = resolve_path(args.out) if args.out else data / "leakage_report.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Görüntü sayısı: {report['per_split']}")
    print(f"Birebir kopya (bölümler arası): {len(report['exact_cross_split'])}")
    print(f"Benzer kopya (doku korelasyonu >= {args.near_dup}): {len(report['near_cross_split'])}")
    if report["allowed_cross_split"]:
        print(f"Bilgi: {len(report['allowed_cross_split'])} gerçek görüntü test bölümüyle eşleşti (protokole uygun)")
    print("SONUÇ:", "Sızıntı YOK" if report["leak_free"] else "Sızıntı VAR")
    print("Rapor:", out)
    return 0 if report["leak_free"] else 1


if __name__ == "__main__":
    sys.exit(main())
