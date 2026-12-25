# Ölçüm Senaryoları

VisQC · Sürüm 3 · 17 Aralık 2026 (ilk sürüm: 8 Aralık 2026)
Her senaryo ön onay formundaki bir başarı kriterine karşılık gelir. Her ölçüm bir betikle yapılır ve
`reports/` klasörüne JSON + Markdown rapor bırakır; proje raporundaki sayılar bu dosyalardan alınır.

Araştırma sorusu: *Aydınlatma koşulları ve görüntü çözünürlüğü, gerçek kamera görüntülerindeki hata
tespit başarımını ne ölçüde etkiler?* (S2'de yanıtlanır.)

## Özet

| No | Senaryo | Kabul kriteri | Betik | Sorumlu |
|---|---|---|---|---|
| S1 | Veri seti testi | mAP@0.5 ≥ 0,70; mAP@0.5:0.95 ve sınıf bazında sonuç raporlanır | `evaluate_dataset.py` | Emin |
| S2 | Gerçek görüntüde parça kararı | Doğruluk ≥ %90; yanlış kabul/ret ve kaçırma oranı raporlanır | `capture_images.py`, `evaluate_parts.py` | Mehmet + Emin |
| S3 | Gerçek zamanlı hız | CPU'da (GPU kapalı) ≥ 10 kare/s, 5 dk; GPU ayrıca | `benchmark.py` | Emin |
| S4 | Kayıt bütünlüğü | 100 bağımsız parça muayenesinde 100 tekil kayıt | `live_inspection.py` | Emin |
| S5 | Final canlı gösterim | 20 numuneden ≥ 17 doğru | `live_inspection.py` | Birlikte |
| S6 | Model karşılaştırması | (kriter yok) doğruluk–hız dengesi tablosu | S1 + S3 | Emin |

## S1 — Veri seti testi

- **Veri:** NEU-DET test bölümü (%20, ≈360 görüntü), veri ayrım protokolüne göre sızıntısız.
- **Yöntem:** Her model test bölümünde **bir kez** değerlendirilir.
- **Ölçütler:** mAP@0.5, mAP@0.5:0.95, sınıf bazında kesinlik/duyarlılık/AP, karışıklık matrisi.
- **Komut:** `python scripts/evaluate_dataset.py --weights models/baski2_v8s_640.pt --data data/neu_severstal/data.yaml --imgsz 512`
- **Çıktı:** `reports/S1_*.md/json`, `runs/eval/<ad>/confusion_matrix.png`

## S2 — Gerçek görüntülerde parça bazlı KABUL/RED

- **Numuneler:** Sağlam ve hatalı metal parça/sac yüzeyler; temsilî numune olarak baskı kartları (hatalı: NEU-DET
  **test** bölümü, sağlam: Severstal hatasız görüntüleri). Hatalı numunenin hata türü `--defect-type` ile not edilir.
- **Aydınlatma koşulları:**

  | Kod | Koşul | Açıklama |
  |---|---|---|
  | L0_gun | Gün ışığı | Perde açık, tavan ışığı kapalı (137 lux) |
  | L1_gun_tavan | Gün ışığı + tavan | Perde açık, tavan ışığı açık (185 lux) |
  | L2_oda | Yalnızca tavan | Perde kapalı, tavan ışığı açık (37 lux) |

  Koşullar 25.12.2026'da, model kartlarda çalıştırılmadan önce değiştirildi: L1_led ve L3_los planı (masa lambası, loş ışık)
  kamerada karanlık ve kumlu görüntü beklendiği için bırakıldı.

- **Örnek sayısı:** Her koşulda **en az 30 bağımsız** görüntü (≥ 15 OK + ≥ 15 NOK) → toplam ≥ 90.
- **Kamera ve düzenek (19.12.2026):** Telefon arka kamerası, Windows "Mobil cihazlar" bağlantısıyla
  (kamera 1). Telefon gri fon üzerine konan kartın 20–25 cm üstünde, aşağı bakar; telefon, fon ve kart
  yerleri işaretlidir. Telefon görüntüyü 1280×720 içinde dikey gönderdiği için iki yandaki siyah şeritler
  `camera.crop` ile atılır; kullanılan kare **504×720**. Dizüstü kamerası yakın netleme yapamadığı ve
  düzenek sabitlenemediği için bırakıldı.
- **Çözünürlük:** Özgün (504×720) ve yarıya küçültülmüş (252×360) karşılaştırılır.
- **Karar eşiği:** `defect_conf = 0,26` (önceden sabit), tek görüntü = tek parça.
- **Ölçütler (pozitif sınıf = NOK):** karışıklık matrisi, doğruluk, kesinlik, duyarlılık, F1,
  **yanlış kabul** (hatalı parça KABUL), **yanlış ret** (sağlam parça RED), **kaçırma oranı** = yanlış kabul / hatalı parça sayısı.
- **Komutlar:**
  ```
  python scripts/capture_images.py --lighting L2_oda   # her koşul için tekrarlanır
  python scripts/check_leakage.py --extra data/real
  python scripts/evaluate_parts.py --weights models/baski2_v8s_640.pt --resolutions native,252x360
  ```
- **Çıktı:** `reports/S2_parts_*.md/json`, tahmin listesi `*_predictions.csv`. Aydınlatma × çözünürlük
  tablosu araştırma sorusunun yanıtıdır; veri seti (S1) ile gerçek ortam (S2) arasındaki fark tartışmada yorumlanır.

## S3 — Gerçek zamanlı hız

- **Koşul:** GPU hızlandırması kapalı (`--device cpu`, GPU torch yüklenmeden önce `CUDA_VISIBLE_DEVICES=-1` ile gizlenir; raporda `cuda_available: false`), telefon kamerası 1280×720, kırpılmış kare 504×720,
  model ve `imgsz` raporda belirtilir. Isınma için 5 kare atılır; ardından **300 sn** kesintisiz ölçüm.
- **Ölçütler:** ortalama FPS; çıkarım ve uçtan uca gecikme (ortalama, p50, p95, en yüksek);
  işlemci adı, çekirdek ve iş parçacığı sayısı.
- **Komutlar:**
  ```
  python scripts/benchmark.py --device cpu --duration 300
  python scripts/benchmark.py --device 0   --duration 300     # GPU sonucu ayrı
  ```
- **Çıktı:** `reports/S3_speed_*.json` ve kare bazında `*_frames.csv`.

## S4 — Kayıt bütünlüğü

- **Yöntem:** Otomatik modda 100 bağımsız parça yerleşimi yapılır (ör. 20 numune × 5 kez, her seferinde parça
  alandan çıkarılıp yeniden konur). Operatör her yerleşimi bir sayım çizelgesine işler.
- **Kabul:** Oturumdaki veritabanı kayıt sayısı = 100; her kaydın tekil muayene kimliği ve KABUL/RED kararı var;
  aynı yerleşim için ikinci kayıt yok.
- **Komut:** `python app/live_inspection.py --lighting L2_oda`, ardından panelde ya da CSV'de sayım.

## S5 — Final canlı gösterim (30 Aralık 2026)

- 20 numune (≈ 10 OK + 10 NOK) kamera önüne tek tek getirilir; panelde karar ve kayıt gösterilir.
- **Kabul:** en az 17 doğru karar. Sonuçlar oturum CSV'si olarak rapora eklenir.

## S6 — Model karşılaştırması (doğruluk–hız)

| Model | imgsz | mAP@0.5 (S1) | mAP@0.5:0.95 (S1) | CPU FPS (S3) | GPU FPS (S3) |
|---|---|---|---|---|---|
| YOLOv8n | 640 | 0,737 | 0,421 | 24,9* | 92,7* |
| YOLOv8n | 320 | yapılacak | yapılacak | yapılacak | yapılacak |
| YOLOv8s | 640 | 0,751 | 0,430 | 12,0 | yapılacak |

\* Diskteki karelerle kısa ön ölçüm (CPU 60 sn, GPU 30 sn); kamerayla 5 dakikalık ölçüm değildir, bu yüzden 12,0 ile
doğrudan karşılaştırılamaz. Ayrıntılı ön sonuçlar `reports/S6_model_karsilastirma.md` dosyasındadır.

Düşük donanımlı bir KOBİ ortamı için hangi modelin seçildiği bu tabloyla gerekçelendirilir.
