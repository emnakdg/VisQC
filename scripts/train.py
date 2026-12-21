"""YOLO modelini NEU-DET üzerinde eğitir ve en iyi ağırlığı models/ altına kopyalar.

Kullanım:
    python scripts/train.py --model yolov8n.pt --name neu_v8n_640
    python scripts/train.py --model yolov8s.pt --name neu_v8s_640       # doğruluk-hız karşılaştırması için
    python scripts/train.py --model yolov8n.pt --imgsz 320 --name neu_v8n_320

Eğitimde yalnızca train ve val kullanılır; test bölümü bu betikte hiç okunmaz.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from visqc.config import PROJECT_ROOT, resolve_path  # noqa: E402
from visqc.sysinfo import system_info  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/neu_det_yolo/data.yaml")
    ap.add_argument("--model", default="yolov8n.pt", help="Başlangıç ağırlığı (COCO ön eğitimli)")
    ap.add_argument("--name", required=True, help="Deney adı, ör. neu_v8n_640")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=25, help="Doğrulama iyileşmezse erken durdurma")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="0", help="0 = ilk GPU, cpu = işlemci")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    from ultralytics import YOLO

    data = resolve_path(args.data)
    if not data.exists():
        print(f"HATA: {data} yok. Önce scripts/prepare_neu_det.py çalıştırın.")
        return 1

    model = YOLO(args.model)
    model.train(
        data=str(data),
        epochs=args.epochs,
        patience=args.patience,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        seed=args.seed,
        deterministic=True,
        project=str(PROJECT_ROOT / "runs" / "train"),
        name=args.name,
        exist_ok=True,
        plots=True,
    )

    run_dir = PROJECT_ROOT / "runs" / "train" / args.name
    best = run_dir / "weights" / "best.pt"
    models = PROJECT_ROOT / "models"
    models.mkdir(exist_ok=True)
    dst = models / f"{args.name}.pt"
    shutil.copy2(best, dst)

    meta = {
        "name": args.name,
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "base_model": args.model,
        "data": str(data),
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "seed": args.seed,
        "run_dir": str(run_dir),
        "system": system_info(args.device),
    }
    (models / f"{args.name}.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nEn iyi model: {dst}")
    print("Canlı uygulamada kullanmak için configs/default.yaml -> model.weights değerini bu yola ayarlayın.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
