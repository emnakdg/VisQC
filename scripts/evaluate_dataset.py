"""Senaryo S1: Modeli ayrılmış NEU-DET test bölümünde değerlendirir.

Raporlanan: mAP@0.5 (kabul: >= 0,70), mAP@0.5:0.95, sınıf bazında AP, karışıklık matrisi (görsel).

Kullanım:
    python scripts/evaluate_dataset.py --weights models/neu_v8n_640.pt
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from visqc.classes import TR_NAMES  # noqa: E402
from visqc.config import PROJECT_ROOT, resolve_path  # noqa: E402
from visqc.sysinfo import system_info  # noqa: E402

MAP50_TARGET = 0.70


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", default="data/neu_det_yolo/data.yaml")
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="0")
    args = ap.parse_args()

    from ultralytics import YOLO

    weights = resolve_path(args.weights)
    name = f"{weights.stem}_{args.split}_{args.imgsz}"
    model = YOLO(str(weights))
    m = model.val(
        data=str(resolve_path(args.data)),
        split=args.split,
        imgsz=args.imgsz,
        device=args.device,
        plots=True,
        project=str(PROJECT_ROOT / "runs" / "eval"),
        name=name,
        exist_ok=True,
        verbose=False,
    )

    names = model.names
    per_class = {}
    for i, k in enumerate(m.box.ap_class_index):
        cls = names[int(k)]
        per_class[cls] = {
            "tr": TR_NAMES.get(cls, cls),
            "precision": round(float(m.box.p[i]), 4),
            "recall": round(float(m.box.r[i]), 4),
            "ap50": round(float(m.box.ap50[i]), 4),
            "ap50_95": round(float(m.box.ap[i]), 4),
        }
    result = {
        "scenario": "S1_dataset_test",
        "evaluated_at": datetime.now().isoformat(timespec="seconds"),
        "weights": str(weights),
        "split": args.split,
        "imgsz": args.imgsz,
        "map50": round(float(m.box.map50), 4),
        "map50_95": round(float(m.box.map), 4),
        "precision_mean": round(float(m.box.mp), 4),
        "recall_mean": round(float(m.box.mr), 4),
        "target_map50": MAP50_TARGET,
        "pass": float(m.box.map50) >= MAP50_TARGET,
        "per_class": per_class,
        "plots_dir": str(m.save_dir),  # confusion_matrix.png, PR eğrileri burada
        "system": system_info(args.device),
    }

    reports = PROJECT_ROOT / "reports"
    reports.mkdir(exist_ok=True)
    (reports / f"S1_{name}.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    md = [
        f"# S1 — Veri seti testi: {weights.stem} ({args.split}, imgsz={args.imgsz})",
        "",
        f"- mAP@0.5: **{result['map50']:.3f}** (hedef ≥ {MAP50_TARGET:.2f}) → {'SAĞLANDI' if result['pass'] else 'SAĞLANMADI'}",
        f"- mAP@0.5:0.95: **{result['map50_95']:.3f}**",
        f"- Ortalama kesinlik / duyarlılık: {result['precision_mean']:.3f} / {result['recall_mean']:.3f}",
        f"- Karışıklık matrisi ve eğriler: `{result['plots_dir']}`",
        "",
        "| Sınıf | Kesinlik | Duyarlılık | AP@0.5 | AP@0.5:0.95 |",
        "|---|---|---|---|---|",
    ]
    for c, v in per_class.items():
        md.append(f"| {v['tr']} ({c}) | {v['precision']:.3f} | {v['recall']:.3f} | {v['ap50']:.3f} | {v['ap50_95']:.3f} |")
    (reports / f"S1_{name}.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    print("\n".join(md))
    print(f"\nRapor: {reports / f'S1_{name}.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
