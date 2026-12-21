"""S7b: Karar eşiğini doğrulama verisinde seç, hiç kullanılmamış Severstal görüntülerinde BİR KEZ ölç.

Kural (sonuç görülmeden sabitlendi): 0,05-0,90 arasında 0,01 adımla, dengeli doğruluğu
(NEU ve Severstal duyarlılıklarının ortalaması ile sağlamı kabul oranının ortalaması) en yüksek yapan eşik;
eşitlikte 0,50'ye en yakını. Aynı kural iki modele de uygulanır.
Yeni testte eğitim, doğrulama, S7 ve kart görüntüleri ile bunlara çok benzeyenler yoktur.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from evaluate_severstal import auc, sample_severstal, wilson  # noqa: E402
from make_print_cards import read_used_sources  # noqa: E402

from visqc.config import PROJECT_ROOT, load_config, resolve_path  # noqa: E402
from visqc.dataset import DEFAULT_NEAR_DUP  # noqa: E402
from visqc.detector import Detector  # noqa: E402
from visqc.hashing import detail_signature  # noqa: E402
from visqc.metrics import binary_metrics  # noqa: E402


def pick_threshold(ok, neu, sev) -> tuple[float, float]:
    ok, neu, sev = map(np.asarray, (ok, neu, sev))
    best = []
    for t in np.round(np.arange(0.05, 0.901, 0.01), 2):
        ba = (((neu >= t).mean() + (sev >= t).mean()) / 2 + (ok < t).mean()) / 2
        best.append((round(float(ba), 6), -abs(float(t) - 0.5), float(t)))
    b = max(best)
    return b[2], b[0]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", nargs="+", default=["models/birlesik_v8s_640.pt", "models/neu_v8s_640.pt"])
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--seed", type=int, default=1217)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    cfg = load_config(None)
    root, comb = resolve_path("data/severstal"), resolve_path("data/neu_severstal")
    used = {s.split(":", 1)[1] for s in read_used_sources(["print_cards/kart_listesi.csv", "print_cards_on_kontrol/kart_listesi.csv"])
            if s.startswith("severstal:")}
    with open(resolve_path("reports/S7_severstal_neu_v8s_640_predictions.csv"), encoding="utf-8") as f:
        used |= {r["name"] for r in csv.DictReader(f) if r["label"] != "NEU"}
    with open(comb / "severstal_manifest.csv", encoding="utf-8") as f:
        used |= {r["source"] for r in csv.DictReader(f)}
    paths = sorted((root / "train_images").glob("*.jpg"))
    sig = np.stack([detail_signature(p) for p in paths]).astype(np.float32)
    u = np.array([p.name in used for p in paths])
    near = (sig @ sig[u].T).max(axis=1) >= DEFAULT_NEAR_DUP
    items = sample_severstal(root, a.n, random.Random(a.seed), {f"severstal:{p.name}" for p, x in zip(paths, near | u) if x})
    assert not {i["name"] for i in items} & used
    gray = lambda p: cv2.imread(str(p))  # noqa: E731
    val = {"ok": [], "neu": [], "sev": []}
    for p in sorted((comb / "images" / "val").iterdir()):
        val["ok" if "severstal_OK" in p.name else "sev" if "severstal_NOK" in p.name else "neu"].append(gray(p))
    neu = [(p.stem.rsplit("_", 1)[0], gray(p)) for p in sorted((comb / "images" / "test").iterdir())]
    res = {"scenario": "S7b_yeni_test", "seed": a.seed, "n_per_label": a.n, "excluded_used": int(u.sum()),
           "excluded_near_dup": int((near & ~u).sum()), "val_n": {k: len(v) for k, v in val.items()}, "models": {}}
    for w in a.weights:
        det = Detector.from_config(dict(cfg["model"], device=a.device, conf=0.01), weights=resolve_path(w))
        score = lambda im: max((d.conf for d in det.predict(im)[0]), default=0.0)  # noqa: E731
        t, ba = pick_threshold(*[[score(i) for i in val[k]] for k in ("ok", "neu", "sev")])
        s = [score(cv2.cvtColor(i["image"], cv2.COLOR_GRAY2BGR)) for i in items]
        sn = [(c, score(i)) for c, i in neu]
        y = [i["label"] for i in items]
        m = {"dogrulamada_secilen_esik": t, "dogrulama_dengeli_dogruluk": ba,
             "auc": auc([x for x, l in zip(s, y) if l == "NOK"], [x for x, l in zip(s, y) if l == "OK"])}
        for name, thr in (("esik_0.50", 0.5), ("secilen_esik", t)):
            b = binary_metrics(y, ["NOK" if x >= thr else "OK" for x in s])
            b["accuracy_ga95"] = wilson(b["tp"] + b["tn"], b["n"])
            b["neu_test_RED"] = f"{sum(x >= thr for _, x in sn)}/{len(sn)}"
            b["neu_test_RED_sinif"] = {c: sum(x >= thr for k, x in sn if k == c) for c in sorted({k for k, _ in sn})}
            m[name] = b
        res["models"][Path(w).stem] = m
        with open(PROJECT_ROOT / "reports" / f"S7b_{Path(w).stem}_predictions.csv", "w", newline="", encoding="utf-8") as f:
            wr = csv.writer(f)
            wr.writerow(["name", "x", "label", "class", "max_conf"])
            wr.writerows([i["name"], i["x"], i["label"], i["cls"], round(x, 4)] for i, x in zip(items, s))
    (PROJECT_ROOT / "reports" / "S7b_yeni_test.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
