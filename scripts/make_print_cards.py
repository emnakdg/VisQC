"""S2 / S5 için baskıya hazır temsilî numune kartları üretir.

  Hatalı (NOK) kartlar : NEU-DET **test** bölümünden, sınıf dengeli ve rastgele (eğitim görüntüsü asla).
  Sağlam (OK) kartlar  : Severstal Steel Defect Detection'ın hatasız eğitim görüntülerinden 256x256 kırpıntı.

Seçim yalnızca sabit tohumla rastgele yapılır; modelin tahminine bakılarak kart seçilmez
(aksi halde test yanlı olur). Kırpıntı için tek ölçüt, görüntünün geçerli çelik yüzeyi
olmasıdır (şerit dışındaki siyah alanlar elenir).

Kullanım:
    python scripts/make_print_cards.py --severstal data/severstal

Çıktı (print_cards/):
    kartlar.pdf          A4, kart başına 8x8 cm, 300 dpi; mat kâğıda siyah-beyaz basın
    kart_listesi.csv     kart kimliği, set, etiket, kaynak, sınıf
    images/              kartların dijital hâli (dijital temel ölçüm için)
    manifest_dijital.csv evaluate_parts.py ile dijital temel ölçüm
"""

from __future__ import annotations

import argparse
import csv
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from visqc.classes import NEU_CLASSES, TR_NAMES  # noqa: E402
from visqc.config import resolve_path  # noqa: E402

DPI = 300
CM = DPI / 2.54
A4 = (int(21.0 * CM), int(29.7 * CM))
CARD_CM = 8.0
CROP = 256

# set adı -> (sağlam kart sayısı, hatalı kart sayısı)
SETS = {"S2": (15, 15), "S5": (10, 10)}


def valid_crop(gray: np.ndarray) -> bool:
    """Şerit kenarını, siyah arka planı ve tamamen düz/doymuş alanları eler (modelden bağımsız ölçüt)."""
    if float(np.mean(gray < 20)) >= 0.01 or float(np.mean(gray > 245)) >= 0.01 or float(gray.std()) <= 4.0:
        return False
    # Şerit kenarı: bir sütun ya da satır şeridinin ortalaması genel ortancadan çok sapar
    for axis in (0, 1):
        means = gray.astype(np.float32).mean(axis=axis)
        band = np.convolve(means, np.ones(8) / 8, mode="valid")
        if float(np.max(np.abs(band - np.median(means)))) > 30:
            return False
    return True


def contact_sheet(cands: list[dict], path: Path, cell: int = 180, cols: int = 10) -> None:
    rows = (len(cands) + cols - 1) // cols
    sheet = Image.new("L", (cols * cell, rows * (cell + 22)), 255)
    draw = ImageDraw.Draw(sheet)
    font = load_font(16)
    for k, c in enumerate(cands):
        r, q = divmod(k, cols)
        x, y = q * cell, r * (cell + 22)
        sheet.paste(Image.fromarray(c["image"]).resize((cell - 6, cell - 6)), (x + 3, y + 3))
        draw.text((x + 4, y + cell - 2), c["cand_id"], fill=0, font=font)
    sheet.save(path)


def read_exclusions(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as f:
        return {r["cand_id"].strip(): r["reason"].strip() for r in csv.DictReader(f) if r.get("cand_id")}


def read_used_sources(paths: list[str]) -> set[str]:
    """Önceki kart_listesi.csv dosyalarında kullanılmış kaynak görüntüler (kırpma konumu atılır)."""
    used = set()
    for p in paths:
        with open(resolve_path(p), encoding="utf-8") as f:
            used |= {r["source"].split("@")[0] for r in csv.DictReader(f)}
    return used


def pick_severstal(root: Path, n: int, rng: random.Random, used: set[str] = frozenset()) -> list[dict]:
    with open(root / "train.csv", encoding="utf-8") as f:
        defective = {row["ImageId"] for row in csv.DictReader(f)}
    clean = sorted(p.name for p in (root / "train_images").glob("*.jpg") if p.name not in defective
                   and f"severstal:{p.name}" not in used)
    print(f"Severstal: {len(clean)} hatasız eğitim görüntüsü")
    rng.shuffle(clean)
    out = []
    for name in clean:
        if len(out) >= n:
            break
        img = cv2.imread(str(root / "train_images" / name), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        h, w = img.shape
        for _ in range(20):
            x = rng.randrange(0, w - CROP + 1)
            crop = img[:CROP, x : x + CROP]
            if crop.shape == (CROP, CROP) and valid_crop(crop):
                out.append({"source": f"severstal:{name}@x={x}", "image": crop, "class": "",
                            "cand_id": f"C{len(out) + 1:02d}"})
                break
    if len(out) < n:
        raise RuntimeError(f"Yalnızca {len(out)} geçerli sağlam kırpıntı bulundu")
    return out


def pick_neu_test(neu_root: Path, n: int, rng: random.Random, used: set[str] = frozenset()) -> list[dict]:
    by_class: dict[str, list[dict]] = defaultdict(list)
    with open(neu_root / "split_manifest.csv", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == "test"]  # yalnızca test bölümü
    # Kullanılmış görüntülerin yakın kopya grupları da dışarıda kalır
    used_groups = {r["group"] for r in rows if f"neu_test:{Path(r['file']).name}" in used}
    for r in rows:
        if r["group"] not in used_groups:
            by_class[r["class"]].append(r)
    for c in by_class:
        by_class[c].sort(key=lambda r: r["file"])
        rng.shuffle(by_class[c])
    order = list(NEU_CLASSES)
    rng.shuffle(order)
    picked, i = [], 0
    while len(picked) < n:  # sınıflar arasında sırayla çekerek dengeli seçim
        c = order[i % len(order)]
        if by_class[c]:
            r = by_class[c].pop()
            img = cv2.imread(str(neu_root / r["file"]), cv2.IMREAD_GRAYSCALE)
            picked.append({"source": f"neu_test:{Path(r['file']).name}", "image": img, "class": c})
        i += 1
    return picked


def load_font(size: int):
    for p in ("C:/Windows/Fonts/arial.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def render_pdf(cards: list[dict], pdf_path: Path) -> int:
    card_px = int(CARD_CM * CM)
    cols, rows = 2, 3
    label_h = int(1.0 * CM)
    margin_x = (A4[0] - cols * card_px) // (cols + 1)
    margin_y = (A4[1] - rows * (card_px + label_h)) // (rows + 1)
    font, small = load_font(int(0.38 * CM)), load_font(int(0.28 * CM))
    pages = []
    for start in range(0, len(cards), cols * rows):
        page = Image.new("L", A4, 255)
        draw = ImageDraw.Draw(page)
        for k, card in enumerate(cards[start : start + cols * rows]):
            r, c = divmod(k, cols)
            x = margin_x + c * (card_px + margin_x)
            y = margin_y + r * (card_px + label_h + margin_y)
            page.paste(Image.fromarray(card["image"]).resize((card_px, card_px), Image.LANCZOS), (x, y))
            # Kesim kılavuzu: görüntüden uzak, açık gri köşe işaretleri (model çizik sanmasın)
            d, gap = int(0.4 * CM), int(0.3 * CM)
            for cx, cy, sx, sy in ((x, y, -1, -1), (x + card_px, y, 1, -1),
                                   (x, y + card_px + label_h, -1, 1), (x + card_px, y + card_px + label_h, 1, 1)):
                ox, oy = cx + sx * gap, cy + sy * gap
                draw.line([(ox, oy), (ox + sx * d, oy)], fill=200, width=3)
                draw.line([(ox, oy), (ox, oy + sy * d)], fill=200, width=3)
            draw.text((x, y + card_px + int(0.15 * CM)), card["card_id"], fill=0, font=font)
            draw.text((x, y + card_px + int(0.6 * CM)), card["note"], fill=90, font=small)
        pages.append(page)
    pages[0].save(pdf_path, save_all=True, append_images=pages[1:], resolution=DPI)
    return len(pages)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--severstal", default="data/severstal", help="train.csv ve train_images/ içeren klasör")
    ap.add_argument("--neu", default="data/neu_det_yolo")
    ap.add_argument("--out", default="print_cards")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--exclude-list", nargs="*", default=[], help="Kartları tekrar kullanılmayacak kart_listesi.csv dosyaları")
    ap.add_argument("--ok-pool", type=int, default=60, help="Gözle incelenecek sağlam aday sayısı")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    out = resolve_path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)

    n_ok = sum(v[0] for v in SETS.values())
    n_nok = sum(v[1] for v in SETS.values())
    used = read_used_sources(args.exclude_list)
    print(f"Hariç tutulan kaynak görüntü: {len(used)}")
    candidates = pick_severstal(resolve_path(args.severstal), args.ok_pool, rng, used)
    contact_sheet(candidates, out / "ok_adaylar.png")
    # Görsel inceleme (model çalıştırılmadan): görünür leke/kusur içeren adaylar gerekçesiyle elenir
    excluded = read_exclusions(out / "ok_eleme.csv")
    ok_pool = [c for c in candidates if c["cand_id"] not in excluded]
    print(f"Sağlam adaylar: {len(candidates)}, görsel incelemeyle elenen: {len(excluded)}, kalan: {len(ok_pool)}")
    if not excluded:
        print(f"UYARI: {out / 'ok_eleme.csv'} yok. Önce {out / 'ok_adaylar.png'} gözle incelenmeli.")
    if len(ok_pool) < n_ok:
        print(f"HATA: {n_ok} sağlam kart gerekli; --ok-pool değerini artırın.")
        return 1
    ok_pool = ok_pool[:n_ok]
    nok_pool = pick_neu_test(resolve_path(args.neu), n_nok, rng, used)

    cards = []
    for set_name, (k_ok, k_nok) in SETS.items():
        items = [("OK", ok_pool.pop(0)) for _ in range(k_ok)] + [("NOK", nok_pool.pop(0)) for _ in range(k_nok)]
        rng.shuffle(items)  # baskıda sağlam/hatalı karışık sırada
        counters = {"OK": 0, "NOK": 0}
        for label, item in items:
            counters[label] += 1
            card_id = f"{set_name}-{label}-{counters[label]:02d}"
            note = f"{set_name} · " + ("sağlam" if label == "OK" else f"hatalı: {TR_NAMES[item['class']]}")
            fname = f"{card_id}.png"
            cv2.imwrite(str(out / "images" / fname), item["image"])
            cards.append({**item, "card_id": card_id, "set": set_name, "label": label, "note": note, "file": fname})

    with open(out / "kart_listesi.csv", "w", newline="", encoding="utf-8") as f:
        fields = ["card_id", "set", "label", "class", "source", "cand_id", "file"]
        wr = csv.DictWriter(f, fieldnames=fields)
        wr.writeheader()
        wr.writerows({k: c.get(k, "") for k in fields} for c in cards)
    with open(out / "manifest_dijital.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=["path", "label", "lighting", "part_id", "defect_type"])
        wr.writeheader()
        wr.writerows({"path": f"images/{c['file']}", "label": c["label"], "lighting": f"dijital_{c['set']}",
                      "part_id": c["card_id"], "defect_type": c["class"]} for c in cards)

    n_pages = render_pdf(cards, out / "kartlar.pdf")
    print(f"{len(cards)} kart ({n_ok} sağlam, {n_nok} hatalı), {n_pages} sayfa -> {out / 'kartlar.pdf'}")
    print(f"Kart listesi: {out / 'kart_listesi.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
