"""Kalibrasyon (D) kartlarında model, giriş boyutu ve yumuşatma için eşik taraması.

Her kartın kırpması 10 kez birkaç piksel kaydırılır; böylece eşik tek bir şanslı kırpmaya göre seçilmez.
"S5" kartları ayar içindir. "S2" sağlam kartlarının baskı dokusu eğitimde kullanıldığından S2 satırları iyimserdir.

    python scripts/calibrate_cards.py baski2_v8s_640:512:1      # model:giriş boyutu:yumuşatma
"""
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from visqc.config import load_config, resolve_path
from visqc.detector import Detector
from visqc.preprocess import Preprocessor
cfg = load_config(None)
rows = list(csv.DictReader(open("data/kalibrasyon/kart_kodlari.csv", encoding="utf-8")))
y = np.array(["NOK" in r["card_id"] for r in rows]); s5 = np.array([r["role"] == "ayar" for r in rows]); l2 = np.array(["L2_" in r["path"] for r in rows])
imgs = [cv2.imread("data/kalibrasyon/" + r["path"]) for r in rows]; pre = Preprocessor(**cfg["preprocess"]); box = [pre.find_card(i) for i in imgs]
rng = np.random.default_rng(0); J = [(0, 0, 0)] + [tuple(rng.integers(-9, 10, 3)) for _ in range(9)]
def crop(i, b, j, s):
    x, yy, w, h = b; n = w + j[2]; x = max(0, x + j[0]); yy = max(0, yy + j[1]); g = cv2.cvtColor(i[yy:yy+n, x:x+n], cv2.COLOR_BGR2GRAY)
    return cv2.cvtColor(cv2.GaussianBlur(g, (0, 0), s), cv2.COLOR_GRAY2BGR)
T = np.arange(.12, .5, .02)
for a in sys.argv[1:]:
    w, z, s = a.split(":"); det = Detector.from_config({**cfg["model"], "device": 0, "conf": .01, "imgsz": int(z)}, weights=resolve_path(f"models/{w}.pt"))
    M = np.array([[max([k.conf for k in det.predict(crop(i, b, j, float(s)))[0]], default=0.) for j in J] for i, b in zip(imgs, box)])
    print(a, "| kirpma basina ortalama dogruluk %")
    for n, m in (("S5 gunduz", s5 & ~l2), ("S5 aksam", s5 & l2), ("S2 gunduz", ~s5 & ~l2), ("S2 aksam", ~s5 & l2), ("S5 hepsi", s5)):
        print(f"   {n:10s}", " ".join(f"{100*((M[m]>=t)==y[m][:,None]).mean():3.0f}" for t in T))
    # 10 kırpmadan rastgele 5 kare, en az 2 kare
    print("   S5 parca  ", " ".join(f"{100*np.mean([(((M[s5][:, q]>=t).sum(1)>=2)==y[s5]).mean() for q in [rng.permutation(10)[:5] for _ in range(20)]]):3.0f}" for t in T))
print("   esik      ", " ".join(f"{100*t:3.0f}" for t in T))
