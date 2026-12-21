"""S1 hata analizi: sınıf bazında kaçırma nedenleri, kutu boyutu ve kontrast (NEU-DET test bölümü).

Yalnızca tanı amaçlıdır; eşik ya da model bu analize göre değiştirilmez.
    python scripts/analyze_errors.py --weights models/neu_v8s_640.pt --device 0
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from visqc.camera import list_images  # noqa: E402
from visqc.classes import NEU_CLASSES, TR_NAMES, class_from_filename  # noqa: E402
from visqc.config import PROJECT_ROOT, load_config, resolve_path  # noqa: E402
from visqc.detector import Detector  # noqa: E402


def iou(a, b) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    i = w * h
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i)


def match(gts, dets, thr: float) -> dict[int, int]:
    """Aynı sınıfta, güven sırasıyla bire bir eşleme: gt -> tespit."""
    out: dict[int, int] = {}
    for j in sorted(range(len(dets)), key=lambda k: -dets[k].conf):
        c = [(iou(g["box"], dets[j].xyxy), i) for i, g in enumerate(gts) if i not in out and g["cls"] == dets[j].cls_name]
        if c and max(c)[0] >= thr:
            out[max(c)[1]] = j
    return out


def contrast(g: np.ndarray, boxes: list, b) -> float | None:
    """Kutu içi ile hiçbir kutuda olmayan zemin arasındaki ortalama farkı / zemin sapması."""
    m = np.ones(g.shape, bool)
    for q in boxes:
        x1, y1, x2, y2 = (int(round(v)) for v in q)
        m[y1:y2, x1:x2] = False
    x1, y1, x2, y2 = (int(round(v)) for v in b)
    inner = g[y1:y2, x1:x2]
    if m.sum() < 400 or not inner.size:
        return None
    return float(abs(inner.mean() - g[m].mean()) / (g[m].std() + 1e-6))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", default="models/neu_v8s_640.pt")
    ap.add_argument("--data", default="data/neu_det_yolo")
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    cfg = load_config(None)
    conf = 0.25  # rapordaki tabloyla aynı kalması için sabit
    det = Detector.from_config(dict(cfg["model"], device=a.device, conf=conf), weights=resolve_path(a.weights))
    root = resolve_path(a.data)
    names = det.model.names
    S = {c: dict(gt=0, bulunan=0, konum_hatasi=0, sinif_karisikligi=0, tespit_yok=0, iou30=0, tespit=0, yanlis_tespit=0,
                 goruntu=0, goruntu_nok=0, alan=[], kontrast=[], kontrast_bulunan=[], kontrast_kacan=[]) for c in NEU_CLASSES}
    tiles = []
    for p in list_images(root / "images" / "test"):
        img = cv2.imread(str(p))
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
        h, w = g.shape
        gts = []
        for line in (root / "labels" / "test" / f"{p.stem}.txt").read_text().splitlines():
            c, x, y, bw, bh = (float(v) for v in line.split())
            gts.append(dict(cls=names[int(c)], box=((x - bw / 2) * w, (y - bh / 2) * h, (x + bw / 2) * w, (y + bh / 2) * h)))
        dets, _ = det.predict(img)
        ic = class_from_filename(p.name)
        S[ic]["goruntu"] += 1
        S[ic]["goruntu_nok"] += any(d.conf >= cfg["decision"]["defect_conf"] for d in dets)
        hit = match(gts, dets, 0.5)
        hit30 = match(gts, dets, 0.3)
        for j, d in enumerate(dets):
            if d.cls_name not in S:
                continue  # birleşik modelin NEU dışı sınıfı
            S[d.cls_name]["tespit"] += 1
            S[d.cls_name]["yanlis_tespit"] += j not in hit.values()
        boxes = [q["box"] for q in gts]
        for i, q in enumerate(gts):
            s = S[q["cls"]]
            s["gt"] += 1
            s["iou30"] += i in hit30
            s["alan"].append((q["box"][2] - q["box"][0]) * (q["box"][3] - q["box"][1]) / (w * h))
            k = contrast(g, boxes, q["box"])
            if k is not None:
                s["kontrast"].append(k)
                s["kontrast_bulunan" if i in hit else "kontrast_kacan"].append(k)
            if i in hit:
                s["bulunan"] += 1
            elif any(d.cls_name != q["cls"] and iou(q["box"], d.xyxy) >= 0.5 for d in dets):
                s["sinif_karisikligi"] += 1
            elif any(d.cls_name == q["cls"] and iou(q["box"], d.xyxy) >= 0.1 for d in dets):
                s["konum_hatasi"] += 1
            else:
                s["tespit_yok"] += 1
        if ic == "crazing":
            big = cv2.resize(img, (400, 400), interpolation=cv2.INTER_CUBIC)
            for q in gts:
                cv2.rectangle(big, *[tuple(int(v * 2) for v in q["box"][z:z + 2]) for z in (0, 2)], (0, 200, 0), 3)
            for d in dets:
                cv2.rectangle(big, *[tuple(int(v * 2) for v in d.xyxy[z:z + 2]) for z in (0, 2)], (0, 0, 230), 2)
            tiles.append((p.stem, len(hit) / len(gts), big))
    rows = {}
    for c, s in S.items():
        med = lambda v: round(float(np.median(v)), 3) if v else None  # noqa: E731
        rows[c] = {k: v for k, v in s.items() if not isinstance(v, list)}
        rows[c] |= {"kutu_goruntu": round(s["gt"] / s["goruntu"], 2), "alan_medyan": med(s["alan"]),
                    "kontrast_medyan": med(s["kontrast"]), "kontrast_n": len(s["kontrast"]),
                    "kontrast_bulunan": med(s["kontrast_bulunan"]), "kontrast_kacan": med(s["kontrast_kacan"])}
        print(TR_NAMES[c], rows[c])
    out = PROJECT_ROOT / "reports" / f"S1_hata_analizi_{Path(a.weights).stem}.json"
    out.write_text(json.dumps({"conf": conf, "iou": 0.5, "siniflar": rows}, ensure_ascii=False, indent=2), encoding="utf-8")
    # Sabit kural: dosya adına göre ilk 8 çatlak görüntüsü (sonuca bakılarak seçilmez)
    sel = [t[2] for t in sorted(tiles)[:8]]
    sheet = np.vstack([np.hstack([cv2.copyMakeBorder(t, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=(255,) * 3) for t in sel[r:r + 4]]) for r in (0, 4)])
    g = PROJECT_ROOT / "reports" / "gorseller"
    g.mkdir(exist_ok=True)
    cv2.imwrite(str(g / f"catlak_ornekler{"" if Path(a.weights).stem == "neu_v8s_640" else "_" + Path(a.weights).stem}.png"), sheet)
    return 0


if __name__ == "__main__":
    sys.exit(main())
