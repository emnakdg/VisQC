"""S7: Bağımsız veriyle doğrulama ve veri kaynağı etkisi (Severstal).

Kart testinde hatalı görüntüler NEU-DET'ten, sağlamlar Severstal'den gelir. Burada sağlam ve hatalı
görüntülerin İKİSİ DE Severstal'den alınır; böylece karar, veri kaynağı farkından yararlanamaz.

Önceden sabitlenen kurallar: defect_conf ayar dosyasındaki değerdir ve değiştirilmez; örnekler sabit tohumla
rastgele seçilir; kart setlerinde kullanılan görüntüler hariçtir; aynı geçerlilik süzgeci iki gruba da uygulanır.
Gözle eleme yapılmaz, veri setinin kendi etiketleri kullanılır.

    python scripts/evaluate_severstal.py --n 500 --device 0
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from make_print_cards import CROP, read_used_sources, valid_crop  # noqa: E402

from visqc.config import PROJECT_ROOT, load_config, resolve_path  # noqa: E402
from visqc.detector import Detector  # noqa: E402
from visqc.metrics import binary_metrics  # noqa: E402


def rle_mask(rle: str, h: int, w: int) -> np.ndarray:
    """Severstal RLE: sütun öncelikli, 1'den başlar."""
    v = np.array(rle.split(), dtype=int)
    m = np.zeros(h * w, np.uint8)
    for s, n in zip(v[::2] - 1, v[1::2]):
        m[s : s + n] = 1
    return m.reshape((h, w), order="F")


def wilson(k: int, n: int) -> tuple[float, float]:
    if not n:
        return (float("nan"),) * 2
    z, p = 1.96, k / n
    c, d = p + z * z / (2 * n), 1 + z * z / n
    e = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - e) / d, (c + e) / d


def auc(pos, neg) -> float:
    """Rastgele bir pozitifin rastgele bir negatiften yüksek puan alma olasılığı (eşitlik 0,5)."""
    p, n = np.asarray(pos, float)[:, None], np.asarray(neg, float)[None, :]
    return float((p > n).mean() + 0.5 * (p == n).mean())


def features(g: np.ndarray) -> dict[str, float]:
    g = cv2.resize(g, (200, 200), interpolation=cv2.INTER_AREA).astype(np.float32)
    return {"parlaklık": float(g.mean()), "kontrast": float(g.std()),
            "keskinlik": float(cv2.Laplacian(g, cv2.CV_32F).std())}


def sample_severstal(root: Path, n: int, rng: random.Random, used: set[str]):
    ann = defaultdict(list)
    with open(root / "train.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            ann[r["ImageId"]].append((r["ClassId"], r["EncodedPixels"]))
    names = [p.name for p in sorted((root / "train_images").glob("*.jpg")) if f"severstal:{p.name}" not in used]
    groups = {"OK": [x for x in names if x not in ann], "NOK": [x for x in names if x in ann]}
    out = []
    for label, pool in groups.items():
        rng.shuffle(pool)
        got = 0
        for name in pool:
            if got >= n:
                break
            img = cv2.imread(str(root / "train_images" / name), cv2.IMREAD_GRAYSCALE)
            h, w = img.shape
            cls, cols = "", None
            if label == "NOK":
                cls, rle = rng.choice(ann[name])
                cols = np.flatnonzero(rle_mask(rle, h, w).any(axis=0))
            for _ in range(20):
                if cols is None:
                    x = rng.randrange(0, w - CROP + 1)
                else:  # rastgele bir hata sütunu kırpıntının orta yarısına düşsün
                    x = int(np.clip(rng.choice(list(cols)) - rng.randrange(CROP // 4, 3 * CROP // 4), 0, w - CROP))
                crop = img[:CROP, x : x + CROP]
                if valid_crop(crop):
                    out.append(dict(name=name, x=x, label=label, cls=cls, image=crop))
                    got += 1
                    break
        if got < n:
            raise RuntimeError(f"{label}: yalnızca {got} geçerli örnek")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--severstal", default="data/severstal")
    ap.add_argument("--neu", default="data/neu_det_yolo")
    ap.add_argument("--weights", nargs="+", default=["models/neu_v8s_640.pt", "models/neu_v8n_640.pt"])
    ap.add_argument("--n", type=int, default=500, help="Her etiketten örnek sayısı")
    ap.add_argument("--seed", type=int, default=77)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--tag", default="", help="Çıktı adına eklenir (önceki raporun üzerine yazmamak için)")
    ap.add_argument("--exclude-list", nargs="*",
                    default=["print_cards/kart_listesi.csv", "print_cards_on_kontrol/kart_listesi.csv"])
    a = ap.parse_args()
    cfg = load_config(None)
    thr = cfg["decision"]["defect_conf"]
    items = sample_severstal(resolve_path(a.severstal), a.n, random.Random(a.seed), read_used_sources(a.exclude_list))
    with open(resolve_path(a.neu) / "split_manifest.csv", encoding="utf-8") as f:
        neu = [dict(name=r["file"], label="NEU", cls=r["class"], x=0,
                    image=cv2.imread(str(resolve_path(a.neu) / r["file"]), cv2.IMREAD_GRAYSCALE))
               for r in csv.DictReader(f) if r["split"] == "test"]
    allitems = items + neu
    result = {"scenario": "S7_severstal", "seed": a.seed, "n_per_label": a.n, "defect_conf": thr, "models": {}}
    for wpath in a.weights:
        det = Detector.from_config(dict(cfg["model"], device=a.device, conf=0.01), weights=resolve_path(wpath))
        for it in allitems:
            dets, _ = det.predict(cv2.cvtColor(it["image"], cv2.COLOR_GRAY2BGR))
            best = max(dets, key=lambda d: d.conf, default=None)
            it["score"], it["pred"] = (best.conf, best.cls_name) if best else (0.0, "")
        g = {k: [i for i in allitems if i["label"] == k] for k in ("OK", "NOK", "NEU")}
        m = {"ayni_kaynak": binary_metrics([i["label"] for i in items],
                                           ["NOK" if i["score"] >= thr else "OK" for i in items])}
        m["ayni_kaynak_auc"] = auc([i["score"] for i in g["NOK"]], [i["score"] for i in g["OK"]])
        m["farkli_kaynak_auc"] = auc([i["score"] for i in g["NEU"]], [i["score"] for i in g["OK"]])
        for k, v in g.items():
            c = sum(i["score"] >= thr for i in v)
            m[f"NOK_karar_{k}"] = {"k": c, "n": len(v), "oran": c / len(v), "ga95": wilson(c, len(v))}
        m["sinif"] = {}
        for c in sorted({i["cls"] for i in g["NOK"]}):
            v = [i["score"] >= thr for i in g["NOK"] if i["cls"] == c]
            m["sinif"][c] = {"k": sum(v), "n": len(v)}
        result["models"][Path(wpath).stem] = m
        with open(PROJECT_ROOT / "reports" / f"S7_severstal_{Path(wpath).stem}_predictions.csv", "w", newline="", encoding="utf-8") as f:
            wr = csv.writer(f)
            wr.writerow(["name", "x", "label", "class", "max_conf", "pred_class"])
            wr.writerows([i["name"], i["x"], i["label"], i["cls"], round(i["score"], 4), i["pred"]] for i in allitems)
    # Hatadan bağımsız basit görüntü özellikleri kaynakları ne kadar ayırıyor? (0,5 = ayırmıyor)
    feats = {k: [features(i["image"]) for i in allitems if i["label"] == k] for k in ("OK", "NOK", "NEU")}
    sep = lambda p, n, k: max(v := auc([f[k] for f in p], [f[k] for f in n]), 1 - v)  # noqa: E731
    result["ozellik_auc"] = {k: {"NEU-Severstal_OK": sep(feats["NEU"], feats["OK"], k),
                                 "Severstal_NOK-OK": sep(feats["NOK"], feats["OK"], k)} for k in feats["OK"][0]}
    out = PROJECT_ROOT / "reports" / f"S7_severstal{a.tag}.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
