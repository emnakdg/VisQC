# VisQC — Claude için proje rehberi

Bu dosya projeye ilk kez bakan kişinin (ve Claude'un) projeyi hızlıca anlaması için yazıldı.
Kurulum ve komutların ayrıntısı [README.md](README.md), güncel durum [docs/ilerleme_durumu.md](docs/ilerleme_durumu.md) içindedir.

**Yanıt ve belge dili Türkçedir.** Commit mesajlarına Claude ortak yazar satırı eklenmez.

## Proje nedir

KTO Karatay Üniversitesi, İleri Araştırma Konuları dersi final grup projesi (hoca: Dr. Öğr. Üyesi Metin Pekgör).
Teslim **30.12.2026**: çalışan sistem + rapor.

Kamera görüntüsünde metal yüzey hatalarını YOLOv8 ile bulur, **parça başına tek** KABUL/RED kararı verir,
kararı SQLite'a muayene kimliğiyle (`P20261219-0001`) kaydeder ve Streamlit panelinde gösterir.
"Yeni algoritma" iddiası yoktur; katkı, ölçüm disiplini ve gerçek kamera deneyidir.

```
kamera (telefon) → kırpma → kart bulma + gri + yumuşatma → YOLOv8 → 5 karelik parça kararı → SQLite → panel
```

## Hocanın başarı ölçütleri

| Ölçüt | Hedef | Durum |
|---|---|---|
| Test bölümünde mAP@0.5 (mAP@0.5:0.95 ayrıca) | ≥ 0,70 | 0,753 / 0,443 ✅ |
| CPU'da, GPU gizli, kamerayla 5 dk | ≥ 10 FPS | **11,8 FPS** ✅ (25.12, canlı model); GPU'da 21,4 FPS (kamera sınırlıyor) |
| Bağımsız OK/NOK parça testi doğruluğu | ≥ %90 | Dijital: 0,929 (uyarlama öncesi model); **kamerayla 0,856, sağlanmadı** (25.12, `reports/S2_sonuc_ozeti.md`) |
| Gerçek/temsilî kamera görüntüsü, 3 ışık koşulu | ≥ 30 görüntü | 90 kare (30 kart × 3 ışık) ✅ |
| 100 parça yerleştirmede 100 tekil kayıt (S4) | 100/100 | Yapılmadı |
| Final gösterimi (S5) | 20'de ≥ 17 doğru | Yapılmadı |
| IEEE kaynakça | ≥ 10 yayın | 17 kaynak, `docs/kaynakca.md` |

Hocanın ara kontrolden sonraki ek istekleri (kâğıt ↔ metal sınırlılığı, lux ölçümü, çatlak analizi,
farklı veri seti etkisi, mümkünse gerçek metal deneyi) `docs/ilerleme_durumu.md` tablosunda takip edilir.

## Şu anki durum (25.12.2026)

1. Model: `models/baski2_v8s_640.pt` (YOLOv8s; NEU-DET + Severstal, ardından baskı benzetimiyle ek eğitim).
   Giriş 512, `blur_sigma` 1,0, `decision.defect_conf` 0,26. **Bu ayarlar sabittir.**
2. Kamera: telefon, Windows "Mobil cihazlar" ile bağlı (`camera.source: 1`). Telefon kartın 20–25 cm üstünde,
   gri fon üzerinde aşağı bakar. `camera.crop` iki yandaki siyah şeritleri atar (kare 504×720).
3. Neden ek eğitim: önceki model (`birlesik_v8s_640`) basılı kartın kamera görüntüsünde hatalıyı sağlamdan ayıramadı;
   ön işleme bunu düzeltmedi (ayrıntı: protokol, Sürüm 4).
4. S2 kart çekimi ve hız ölçümleri bitti (25.12). Sonuca bakılıp model ya da eşik **değiştirilmez**.
5. **Sıradaki adım:** S4 (D kartlarıyla), S5, rapor ve sunum.

## Bozulmaması gereken kurallar

- **Asıl kartlar** (`print_cards/`) çekilmeden önce model, eşik ve ön işleme sabitlenir; çekimden sonra
  **değiştirilmez**. Asıl kartlarda model çekimden önce **çalıştırılmaz** (dijital halleri dahil).
- **Kalibrasyon kartları** (`print_cards_on_kontrol/`, arkası "D") yalnızca kurulum ve ayar içindir.
  Kayıtları `--lighting DENEME` ya da `data/kalibrasyon/` altında tutulur, S2/S5 sonuçlarına girmez.
  İki sette aynı kart kodları var (S2-OK-01 gibi); karıştırılmamalı.
- Eşik ve ayar seçimi yalnızca doğrulama/kalibrasyon verisinde yapılır; test bölümüne bir kez bakılır.
  Kurala uyulmayan durumlar `docs/veri_ayrim_protokolu.md` içine "sapma" olarak yazılır, gizlenmez.
- `model.conf` (kutu üretme eşiği) `decision.defect_conf`'tan küçük olmalı (test ediliyor).
- CPU ölçümünde GPU `CUDA_VISIBLE_DEVICES=-1` ile gizlenir; rapordaki `cuda_available` alanı `false` olmalı.
- Sonuçlar olduğu gibi raporlanır. Sınırlılıklar: kâğıt ≠ metal; kartlarda sağlam (Severstal) ve hatalı (NEU)
  görüntüler farklı veri setlerinden; hatalı kart kaynakları S1 testinde de kullanıldı.

## Nerede ne var

| Konu | Dosya |
|---|---|
| Kurulum, komutlar, karar mantığı | `README.md` |
| Güncel durum, sonuçlar, kalan işler | `docs/ilerleme_durumu.md` |
| Veri bölme, kart setleri, ön işleme kararı, sapmalar | `docs/veri_ayrim_protokolu.md` |
| Ölçüm senaryoları S1–S6, ışık koşulları, kamera düzeneği (S7–S8 Severstal deneyleri `reports/` içinde) | `docs/olcum_senaryolari.md` |
| Kaynakça (IEEE) | `docs/kaynakca.md` |
| Tüm ayarlar (kamera, kırpma, ön işleme, model, eşik) | `configs/default.yaml` |
| Ölçüm çıktıları | `reports/` (S1 test, S3 hız, S6 model karşılaştırma, S7 Severstal, S8 birleşik model) |
| Kart listeleri ve PDF'ler | `print_cards/kart_listesi.csv`, `print_cards_on_kontrol/kart_listesi.csv` |

Kod: `visqc/` çekirdek (camera, preprocess, detector, decision, presence, storage, metrics, dataset),
`app/` canlı muayene ve panel, `scripts/` veri hazırlama, eğitim, ölçüm ve çekim betikleri, `tests/` pytest.

## Çalıştırma

Ortam: Python 3.12, sanal ortam OneDrive dışında. Komutlar `VisQC` klasöründe çalıştırılır.

```powershell
pytest                                                         # 48 test
python app/live_inspection.py --manual --lighting DENEME       # canlı muayene, BOŞLUK ile muayene, q çıkış
python scripts/capture_images.py --out data/kalibrasyon --lighting L2_oda --part-prefix D --note "lux=..."
python scripts/evaluate_parts.py --manifest data/real/manifest.csv --resolutions native,252x360
python scripts/benchmark.py --device cpu --duration 300        # 5 dk CPU hız ölçümü
streamlit run app/dashboard.py
```

Veri setleri (NEU-DET, Severstal) depoda yoktur; yeniden eğitim ve S1/S7 için Kaggle'dan indirilir
(README, adım 1). Canlı sistem ve kart deneyleri için depodaki model yeterlidir.
