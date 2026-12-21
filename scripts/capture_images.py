"""Gerçek test görüntüsü çekim aracı (sağlam / hatalı parça, aydınlatma koşulu etiketli).

Kullanım (her aydınlatma koşulu için ayrı çalıştırın):
    python scripts/capture_images.py --lighting L1_led
    python scripts/capture_images.py --lighting L2_oda --part-prefix M   # Mehmet'in çekimleri

Tuşlar:  g = SAĞLAM (OK) kaydet   d = HATALI (NOK) kaydet   q = çık
Her basış bir parçayı temsil eder; aynı parçayı iki kez çekmeyin (bağımsız örnek şartı).
Görüntüler data/real/<aydınlatma>/<OK|NOK>/ altına, bilgiler data/real/manifest.csv dosyasına yazılır.
Bu görüntüler EĞİTİMDE KULLANILMAZ; yalnızca test içindir.
"""

from __future__ import annotations

import argparse
import csv
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2  # noqa: E402

from visqc.camera import FrameSource  # noqa: E402
from visqc.config import load_config, resolve_path  # noqa: E402

FIELDS = ["path", "label", "lighting", "width", "height", "part_id", "defect_type", "captured_at", "note"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lighting", required=True, help="Aydınlatma koşulu etiketi, ör. L1_led, L2_oda, L3_los")
    ap.add_argument("--config", default=None)
    ap.add_argument("--source", default=None, help="Kamera numarası (varsayılan: ayar dosyası)")
    ap.add_argument("--out", default="data/real")
    ap.add_argument("--part-prefix", default="E", help="Parça kimliği öneki (çeken kişinin baş harfi)")
    ap.add_argument("--defect-type", default="", help="Hatalı numunelerin hata türü (ör. scratches)")
    ap.add_argument("--note", default="")
    args = ap.parse_args()

    cfg = load_config(args.config)
    cam = cfg["camera"]
    out = resolve_path(args.out)
    manifest = out / "manifest.csv"
    out.mkdir(parents=True, exist_ok=True)
    new_file = not manifest.exists()

    counts = {"OK": 0, "NOK": 0}
    with FrameSource(args.source or cam["source"], cam["width"], cam["height"], crop=cam.get("crop")) as src, open(
        manifest, "a", newline="", encoding="utf-8"
    ) as f:
        wr = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            wr.writeheader()
        print(f"Çözünürlük: {src.resolution}  kırpma: {src.crop}  |  g = sağlam, d = hatalı, q = çık")
        while True:
            frame = src.read()
            if frame is None:
                print("Kare okunamadı, çıkılıyor.")
                break
            view = frame.copy()
            cv2.putText(
                view,
                f"{args.lighting}  OK:{counts['OK']}  NOK:{counts['NOK']}   [g] saglam  [d] hatali  [q] cik",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA,
            )
            cv2.imshow("VisQC - cekim", view)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key not in (ord("g"), ord("d")):
                continue
            label = "OK" if key == ord("g") else "NOK"
            now = datetime.now()
            part_id = f"{args.part_prefix}{now:%Y%m%d%H%M%S%f}"[:-3]
            folder = out / args.lighting / label
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / f"{part_id}.png"  # kayıpsız biçim
            cv2.imwrite(str(path), frame)
            h, w = frame.shape[:2]
            wr.writerow(
                {
                    "path": path.relative_to(out).as_posix(),
                    "label": label,
                    "lighting": args.lighting,
                    "width": w,
                    "height": h,
                    "part_id": part_id,
                    "defect_type": args.defect_type if label == "NOK" else "",
                    "captured_at": now.isoformat(timespec="seconds"),
                    "note": args.note,
                }
            )
            f.flush()
            counts[label] += 1
            print(f"kaydedildi: {path.name} ({label})")
    cv2.destroyAllWindows()
    print(f"Toplam: {counts}  ->  {manifest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
