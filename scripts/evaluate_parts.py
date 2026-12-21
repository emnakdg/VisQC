"""Senaryo S2: Gerçek kamera görüntülerinde parça bazlı KABUL/RED değerlendirmesi.

Araştırma sorusu: aydınlatma koşulu ve görüntü çözünürlüğü tespit başarımını ne ölçüde etkiler?
Sonuçlar hem toplu hem de (aydınlatma × çözünürlük) kırılımında raporlanır.

Kullanım:
    python scripts/evaluate_parts.py --weights models/neu_v8n_640.pt
    python scripts/evaluate_parts.py --weights models/neu_v8n_640.pt --resolutions native,640x360

Girdi: data/real/manifest.csv (scripts/capture_images.py üretir; elle de doldurulabilir).
Karar eşiği configs/default.yaml -> decision.defect_conf değeridir ve test sırasında DEĞİŞTİRİLMEZ.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2  # noqa: E402

from visqc.config import PROJECT_ROOT, load_config, resolve_path  # noqa: E402
from visqc.decision import aggregate_part  # noqa: E402
from visqc.detector import Detector  # noqa: E402
from visqc.metrics import binary_metrics  # noqa: E402
from visqc.preprocess import Preprocessor, predict_frame  # noqa: E402
from visqc.sysinfo import system_info  # noqa: E402

MIN_IMAGES = 30


def parse_resolution(spec: str) -> tuple[int, int] | None:
    if spec == "native":
        return None
    w, h = spec.lower().split("x")
    return int(w), int(h)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", default=None, help="Varsayılan: ayar dosyasındaki model")
    ap.add_argument("--manifest", default="data/real/manifest.csv")
    ap.add_argument("--resolutions", default="native", help="Virgülle: native,1280x720,640x360")
    ap.add_argument("--config", default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--no-preprocess", action="store_true", help="Ön işlemeyi kapat (dijital görüntüler için)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.device is not None:
        cfg["model"]["device"] = args.device
    det = Detector.from_config(cfg["model"], weights=resolve_path(args.weights or cfg["model"]["weights"]))
    dcfg = cfg["decision"]
    pcfg = dict(cfg.get("preprocess") or {})
    if args.no_preprocess:
        pcfg["enabled"] = False
    pre = Preprocessor.from_config(pcfg)

    manifest = resolve_path(args.manifest)
    base = manifest.parent
    with open(manifest, encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r.get("path")]
    if len(rows) < MIN_IMAGES:
        print(f"UYARI: {len(rows)} görüntü var; hocanın şartı en az {MIN_IMAGES} bağımsız görüntü.")

    preds = []
    for res_spec in args.resolutions.split(","):
        res = parse_resolution(res_spec.strip())
        for r in rows:
            img = cv2.imread(str(base / r["path"]))
            if img is None:
                print("okunamadı:", r["path"])
                continue
            if res:
                img = cv2.resize(img, res, interpolation=cv2.INTER_AREA)
            dets, ms, card_found = predict_frame(det, pre, img)
            part = aggregate_part([dets], dcfg["defect_conf"], 1)  # tek görüntü = tek parça
            preds.append(
                {
                    "path": r["path"],
                    "part_id": r.get("part_id", ""),
                    "lighting": r.get("lighting", ""),
                    "resolution": res_spec.strip() if res else f"native({img.shape[1]}x{img.shape[0]})",
                    "label": r["label"].strip().upper(),
                    "pred": part.verdict,
                    "max_conf": part.max_conf,
                    "defects": json.dumps(part.defects, ensure_ascii=False),
                    "latency_ms": round(ms, 2),
                    "card_found": "" if card_found is None else int(card_found),
                }
            )

    groups: dict[str, list[dict]] = defaultdict(list)
    for p in preds:
        groups[f"{p['lighting']} | {p['resolution']}"].append(p)
    by_group = {
        g: binary_metrics([p["label"] for p in ps], [p["pred"] for p in ps]) for g, ps in sorted(groups.items())
    }
    native = [p for p in preds if p["resolution"].startswith("native")] or preds
    overall = binary_metrics([p["label"] for p in native], [p["pred"] for p in native])

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    reports = PROJECT_ROOT / "reports"
    reports.mkdir(exist_ok=True)
    name = f"S2_parts_{Path(det.weights).stem}_{stamp}"
    with open(reports / f"{name}_predictions.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(preds[0]))
        wr.writeheader()
        wr.writerows(preds)
    result = {
        "scenario": "S2_real_parts",
        "evaluated_at": datetime.now().isoformat(timespec="seconds"),
        "weights": det.weights,
        "defect_conf": dcfg["defect_conf"],
        "preprocess": vars(pre),
        "n_images": len(rows),
        "overall_native": overall,
        "accuracy_target": 0.90,
        "pass_accuracy": (overall["accuracy"] or 0) >= 0.90,
        "by_lighting_and_resolution": by_group,
        "system": system_info(cfg["model"]["device"]),
    }
    (reports / f"{name}.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    def row(label: str, m: dict) -> str:
        f = lambda v: "—" if v is None else f"{v:.3f}"  # noqa: E731
        return (
            f"| {label} | {m['n']} ({m['n_ok']} OK / {m['n_nok']} NOK) | {f(m['accuracy'])} | {f(m['precision'])} | "
            f"{f(m['recall'])} | {f(m['f1'])} | {m['fn_yanlis_kabul']} | {m['fp_yanlis_ret']} | {f(m['miss_rate'])} |"
        )

    header = "| Koşul | Görüntü | Doğruluk | Kesinlik | Duyarlılık | F1 | Yanlış kabul | Yanlış ret | Kaçırma oranı |\n|---|---|---|---|---|---|---|---|---|"
    md = [
        f"# S2 — Gerçek görüntülerde parça bazlı karar ({Path(det.weights).stem})",
        "",
        f"Karar eşiği (defect_conf): {dcfg['defect_conf']} — Pozitif sınıf: NOK (hatalı)",
        "",
        "## Toplu sonuç (özgün çözünürlük)",
        header,
        row("Tümü", overall),
        "",
        "## Aydınlatma × çözünürlük kırılımı",
        header,
        *[row(g, m) for g, m in by_group.items()],
    ]
    (reports / f"{name}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    print(f"\nRapor: {reports / f'{name}.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
