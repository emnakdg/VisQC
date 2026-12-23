# VisQC — Görsel Yüzey Hatası Tespit ve Kalite Kontrol Sistemi

KTO Karatay Üniversitesi · İleri Araştırma Konuları · Uygulamalı Grup Projesi (2026–2027 Güz)
Ekip: Emin Akdağ, Mehmet Sarıyar · Teslim: **30 Aralık 2026**

Kamera görüntüsünde (telefon ya da USB kamera) metal yüzey hatalarını (NEU-DET'teki 6 sınıf) YOLOv8 ile tespit eder,
**parça başına tek** KABUL/RED kararı verir, sonucu SQLite'a kaydeder ve Streamlit panelinde gösterir.

```
kamera ─► ön işleme ─► YOLOv8 ─► güven eşiği + parça bazlı karar ─► tekil muayene kaydı (SQLite) ─► panel
```

## Klasör yapısı

| Yol | İçerik |
|---|---|
| `visqc/` | Çekirdek kod: `camera.py` (kamera/klasör kaynağı, kırpma), `preprocess.py` (kart bulma, gri ton, yumuşatma), `decision.py` (parça kararı), `presence.py` (parça giriş/çıkış algılama), `storage.py` (SQLite), `detector.py` (YOLO), `dataset.py` (dönüşüm, sızıntısız bölme), `metrics.py` |
| `scripts/` | Veri hazırlama, eğitim, değerlendirme ve ölçüm betikleri (S1–S3) |
| `app/` | `live_inspection.py` (canlı muayene), `dashboard.py` (panel) |
| `configs/default.yaml` | Kamera, model, karar eşiği, parça algılama ve kayıt ayarları |
| `docs/` | [İlerleme durumu](docs/ilerleme_durumu.md), [Veri ayrım protokolü](docs/veri_ayrim_protokolu.md), [Ölçüm senaryoları](docs/olcum_senaryolari.md), [Kaynakça](docs/kaynakca.md) |
| `print_cards/` | Asıl test kartları (S2 + S5, 50 kart) ve kart listesi |
| `print_cards_on_kontrol/` | Eski set: yalnızca kurulum ve ön işleme kalibrasyonu ("D" kartları) |
| `tests/` | Otomatik testler (`pytest`) |
| `reports/` | Betiklerin ürettiği ölçüm raporları (JSON + Markdown) — rapora buradan aktarılır |
| `models/` | Depoda canlı model `baski2_v8s_640.pt` ve uyarlama öncesi `birlesik_v8s_640.pt`; diğer modeller ve `data/`, `runs/` git'e girmez |

## Kurulum

Python **3.12** önerilir (3.13 ve üstü için PyTorch desteğini kontrol edin). Sanal ortamı
**OneDrive dışında** oluşturun; binlerce dosyanın eşitlenmesi bilgisayarı yavaşlatır.

```powershell
py -3.12 -m venv $HOME\.venvs\visqc
& $HOME\.venvs\visqc\Scripts\Activate.ps1

# GPU (NVIDIA) varsa:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
# Yalnızca CPU varsa:
# pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

pip install -r requirements.txt
pip install -e .
pytest              # 48 test geçmeli
```

**Veri seti olmadan hızlı deneme:** Depodaki canlı model ve ayarlarla doğrudan çalışır.
Kamera numarası `configs/default.yaml → camera.source` ile seçilir (0 dizüstü kamerası, 1 telefon).
Telefon dışında bir kamerada `camera.crop: null` yapın; o kırpma telefonun dikey görüntüsü içindir.

```powershell
python app/live_inspection.py --manual
```

## Adım adım çalışma akışı

Bütün komutlar `VisQC` klasöründe, sanal ortam etkinken çalıştırılır.

### 1. Veri setini hazırla (veri ayrım protokolü)

NEU-DET'i indirip `data/raw/NEU-DET` altına açın (Kaggle: "NEU surface defect database",
Pascal VOC XML etiketli sürüm). Ardından:

```powershell
python scripts/prepare_neu_det.py --src data/raw/NEU-DET --out data/neu_det_yolo
```

Hazır train/validation ayrımı yok sayılır; tüm görüntüler birebir/benzer kopya grupları korunarak
%70/%10/%20 bölünür. Çıktılar: `data.yaml`, `split_report.json` (sınıf × bölüm tablosu + sızıntı denetimi),
`split_manifest.csv` (her dosyanın bölümü ve özeti).

### 2. Modeli eğit

```powershell
python scripts/train.py --model yolov8n.pt --name neu_v8n_640
python scripts/train.py --model yolov8s.pt --name neu_v8s_640     # doğruluk–hız karşılaştırması
```

En iyi ağırlık `models/<ad>.pt` olarak kopyalanır. Canlı uygulamanın kullanacağı modeli
`configs/default.yaml → model.weights` ile seçin.

### 3. Ölç ve raporla

```powershell
# S1 — test bölümünde mAP@0.5, mAP@0.5:0.95, sınıf bazında AP, karışıklık matrisi
python scripts/evaluate_dataset.py --weights models/neu_v8n_640.pt

# S3 — CPU hızı (GPU kapalı), 5 dakika, kamera ile; GPU sonucu ayrıca
python scripts/benchmark.py --device cpu --duration 300
python scripts/benchmark.py --device 0   --duration 300

# S2 — gerçek görüntü çekimi (her aydınlatma koşulu için) ve parça bazlı değerlendirme
python scripts/capture_images.py --lighting L1_led
python scripts/evaluate_parts.py --weights models/baski2_v8s_640.pt --resolutions native,252x360
```

Gerçek test görüntülerinin eğitim verisine karışmadığını denetlemek için:
`python scripts/check_leakage.py --extra data/real`

### 4. Canlı muayene ve panel

```powershell
python app/live_inspection.py --lighting L1_led          # otomatik: önce boş sahnede 'b'
python app/live_inspection.py --manual                   # elle: her parça için BOŞLUK
streamlit run app/dashboard.py                           # ikinci terminalde
```

Kamera yoksa: `python app/live_inspection.py --manual --source data/neu_det_yolo/images/test`

## Parça bazlı karar mantığı

1. `presence.py` arka plan farkıyla kamera alanına parça girdiğini ve durduğunu algılar.
2. Parça durunca `frames_per_part` (5) kare toplanır; her karede YOLO çalışır.
3. En az `min_defect_frames` (2) karede `defect_conf` (0,26) üzerinde hata varsa **RED**, yoksa **KABUL**.
4. Parça başına **tek** kayıt yazılır (`P20261208-0001` biçiminde kimlik) ve en güçlü hatanın göründüğü kare saklanır.
5. Parça alandan çıkana kadar yeni muayene başlamaz; böylece bekleyen parça ikinci kez sayılmaz.

Eşikler testten **önce** belirlenir ve test sırasında değiştirilmez.

## Görev dağılımı

| İş | Sorumlu | Dosyalar |
|---|---|---|
| Veri hazırlama, eğitim, S1, S3 | Emin | `scripts/prepare_neu_det.py`, `train.py`, `evaluate_dataset.py`, `benchmark.py` |
| Canlı muayene, bütünleştirme, S4 | Emin | `app/live_inspection.py`, `visqc/presence.py`, `visqc/decision.py` |
| Literatür (≥10 IEEE kaynak), mevcut çözümler | Mehmet | rapor bölümleri |
| Panel geliştirme | Mehmet | `app/dashboard.py` |
| Gerçek görüntü çekimi ve S2 | Mehmet (+ Emin) | `scripts/capture_images.py`, `evaluate_parts.py` |
| S5 final gösterimi, rapor | Birlikte | — |

## Lisanslar

- Ultralytics YOLOv8: AGPL-3.0 (akademik kullanım uygun; ticari kullanımda kurumsal lisans gerekir).
- NEU-DET: Northeastern University, akademik amaçla dağıtılır; raporda kaynak gösterilir.
- Severstal Steel Defect Detection: Kaggle yarışma kuralları; veri seti depoda yoktur, Kaggle'dan indirilir.
  Kartlardaki küçük kesitler yalnızca ders projesi içinde kullanılır; bu nedenle depo **özel** (private) tutulur.
- MVTec AD (opsiyonel): CC BY-NC-SA 4.0, ticari olmayan kullanım.
