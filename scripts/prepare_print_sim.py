"""Birleşik eğitim setinin "basılıp telefonla çekilmiş" benzetimini üretir.

Neden: Model, basılı kartın kamera görüntüsündeki kum dokusunu eğitimde hiç görmediği için hatalı ile sağlamı
ayıramadı (23.12.2026 kalibrasyon çekimi). Doku, kalibrasyon setinin yalnızca SAĞLAM ve "egitim" rolündeki (S2 kodlu)
kartlarının fotoğraflarından alınır; NEU test görüntüsü eğitime girmez. "ayar" rolündeki (S5 kodlu) kartlar kullanılmaz.

Benzetim: kart boyutuna büyütme → hafif bulanıklık → ton sıkışması (kalibrasyonda ölçülen doğru) → kum dokusu →
eğik ışık → hafif yumuşatma. Hatalı ve sağlam görüntülere aynı işlem uygulanır. Kutular oransal olduğu için değişmez.

    python scripts/prepare_print_sim.py
"""
from __future__ import annotations

import argparse
import csv
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from visqc.config import resolve_path  # noqa: E402
from visqc.preprocess import Preprocessor  # noqa: E402

GRAIN_CARDS_MAX_DETAIL = 7.0  # dijital hali bundan dokulu kartlar kum dokusu kaynağı olmaz


def highpass(g: np.ndarray, sigma: float) -> np.ndarray:
    g = g.astype(np.float32)
    return g - cv2.GaussianBlur(g, (0, 0), sigma)


def load_grains(calib: Path, cards: Path) -> dict[str, list[np.ndarray]]:
    """Düz dokulu sağlam eğitim kartlarının fotoğraflarından birim sapmalı kum dokusu."""
    pre, out = Preprocessor(enabled=True, blur_sigma=0, margin=0.06), {"L0_gun": [], "L2_oda": []}
    with open(calib / "kart_kodlari.csv", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["role"] == "egitim" and "-OK-" in r["card_id"]]
    for r in rows:
        digital = cv2.imread(str(cards / "images" / f"{r['card_id']}.png"), cv2.IMREAD_GRAYSCALE)
        if highpass(cv2.resize(digital, (450, 450), interpolation=cv2.INTER_CUBIC), 3).std() > GRAIN_CARDS_MAX_DETAIL:
            continue
        img = cv2.imread(str(calib / r["path"]))
        x, y, w, h = pre.find_card(img)
        res = highpass(cv2.cvtColor(img[y : y + h, x : x + w], cv2.COLOR_BGR2GRAY), 8)
        out[r["path"].split("/")[0]].append(res / np.sqrt(cv2.GaussianBlur(res * res, (0, 0), 25)))  # yerel sapma dengelenir
    return out


def simulate(img: np.ndarray, grains: dict[str, list[np.ndarray]], rng: np.random.Generator) -> np.ndarray:
    n = int(rng.integers(400, 471))
    # t = 0: gündüz (127-134 lux), t = 1: yalnızca tavan ışığı (35 lux); ara değerler ara ışıkları temsil eder
    t = float(rng.choice([0.0, 1.0, rng.random()]))
    bank = grains["L2_oda" if t > 0.5 else "L0_gun"]
    g = cv2.resize(img, (n, n), interpolation=cv2.INTER_CUBIC).astype(np.float32)
    g = cv2.GaussianBlur(g, (0, 0), rng.uniform(0.8, 2.0))
    # Kalibrasyonda ölçülen ton doğruları: gündüz 27,8 + 0,72·d; tavan ışığı 60,3 + 0,41·d
    g = (27.8 + 32.5 * t) + rng.uniform(-8, 8) + (0.72 - 0.31 * t) * rng.uniform(0.88, 1.12) * g
    gr = bank[rng.integers(len(bank))]
    if rng.random() < 0.5:
        gr = gr[:, ::-1]
    if rng.random() < 0.5:
        gr = gr[::-1]
    s = rng.uniform(0.9, 1.15) * n / gr.shape[0]
    gr = cv2.resize(gr, None, fx=s, fy=s, interpolation=cv2.INTER_LINEAR)
    gr = np.pad(gr, n // 2, mode="symmetric")  # aynalama: karolar arasında dikiş izi kalmaz
    oy, ox = rng.integers(0, gr.shape[0] - n), rng.integers(0, gr.shape[1] - n)
    gr = gr[oy : oy + n, ox : ox + n]
    # Doku sapması: gündüz orta tonda ~28, tavan ışığında ~5-12
    day = np.interp(g, [40, 65, 105, 130, 165, 190, 230], [16, 21, 28, 27, 19, 14, 8])
    amp = ((1 - t) * day + t * 8.5) * rng.uniform(0.6, 1.35)
    g = g + gr * amp.astype(np.float32)
    if rng.random() < 0.5:  # yamuk duran kart: kırpmanın köşesinde ince fon üçgeni kalır (kutular en çok %3 kayar)
        d = 0.03 * n
        src = np.float32([[0, 0], [n, 0], [n, n], [0, n]])
        dst = src + rng.uniform(-d, d, (4, 2)).astype(np.float32)
        g = cv2.warpPerspective(g, cv2.getPerspectiveTransform(src, dst), (n, n), borderValue=float(rng.uniform(120, 175)))
    a, b = rng.uniform(-0.12, 0.12, 2)
    yy, xx = np.mgrid[0:n, 0:n] / n - 0.5
    g = g * (1 + a * xx + b * yy) * rng.uniform(0.85, 1.15)
    s = rng.uniform(0, 1.2)
    if s > 0.3:
        g = cv2.GaussianBlur(g, (0, 0), s)
    return np.clip(g, 0, 255).astype(np.uint8)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default="data/neu_severstal")
    ap.add_argument("--calib", default="data/kalibrasyon")
    ap.add_argument("--cards", default="print_cards_on_kontrol")
    ap.add_argument("--out", default="data/neu_severstal_baski2")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    src, out = resolve_path(a.src), resolve_path(a.out)
    grains = load_grains(resolve_path(a.calib), resolve_path(a.cards))
    print("Kum dokusu kaynağı:", {k: len(v) for k, v in grains.items()})
    rng = np.random.default_rng(a.seed)
    for split in ("train", "val"):  # test bölümüne dokunulmaz
        for d in ("images", "labels"):
            (out / d / split).mkdir(parents=True, exist_ok=True)
        files = sorted(p for p in (src / "images" / split).iterdir() if p.suffix.lower() in (".jpg", ".png"))
        for p in files:
            img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            cv2.imwrite(str(out / "images" / split / f"baski_{p.stem}.jpg"), simulate(img, grains, rng),
                        [cv2.IMWRITE_JPEG_QUALITY, 95])
            shutil.copy2(src / "labels" / split / f"{p.stem}.txt", out / "labels" / split / f"baski_{p.stem}.txt")
        print(f"{split}: {len(files)} görüntü")
    names = (src / "data.yaml").read_text(encoding="utf-8").split("nc:", 1)[1]
    lists = "".join(f"{s}:\n  - {(src / 'images' / s).as_posix()}\n  - {(out / 'images' / s).as_posix()}\n"
                    for s in ("train", "val"))
    (out / "data.yaml").write_text(f"{lists}nc:{names}", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
