# VisQC — İlerleme durumu (25.12.2026)

Teslim: **30.12.2026** · 16.12 ilerleme maili gönderildi, hocanın ek istekleri aşağıda.

## Tamamlananlar

| Konu | Sonuç | Dosya |
|---|---|---|
| Yazılım iskeleti | Kamera → YOLOv8 → 5 karelik parça kararı → SQLite (muayene kimliği) → Streamlit paneli; 44 otomatik test geçiyor | `visqc/`, `app/`, `tests/` |
| Veri ayrımı + sızıntı kontrolü | NEU-DET sınıf başına 210/30/60; bölümler arası kopya yok. dHash'in sahte kopya bulgusu ve düzeltmesi belgelendi | `docs/veri_ayrim_protokolu.md` |
| Ölçüm senaryoları | S1–S6 ve 3 aydınlatma koşulu (L1_led, L2_oda, L3_los) tanımlı | `docs/olcum_senaryolari.md` |
| Model eğitimi | YOLOv8n, YOLOv8s (NEU-DET) ve birleşik YOLOv8s (NEU-DET + Severstal); **canlı sistemde `baski2_v8s_640`, eşik 0,26 (23.12)** | `models/`, `reports/S8_birlesik_model.md` |
| S1 — Uyarlama öncesi model | Birleşik model: mAP@0.5 **0,763** (hedef ≥ 0,70 ✅), mAP@0.5:0.95 0,436; en zayıf sınıflar çatlak ağı (0,44) ve haddeleme izi (0,60) | `reports/S1_birlesik_v8s_640_test_640.md` |
| S1 — Test bölümü (canlı model) | `baski2_v8s_640`, giriş 512: mAP@0.5 **0,753** (hedef ≥ 0,70 ✅), mAP@0.5:0.95 0,443; en zayıf çatlak ağı 0,44 ve haddeleme izi 0,60 | `reports/S1_baski2_v8s_640_test_512.md` |
| Kalibrasyon çekimi | 23.12: 50 D kartı × 2 ışık (gündüz 127-134 lux; yalnızca tavan ışığı 35 lux). Uyarlama öncesi model kartları ayıramadı | `data/kalibrasyon/manifest.csv` |
| Kameraya uyarlama | Baskı benzetimiyle ek eğitim; ayar kartlarında ≈ %94-95 (iyimser, sonuç değildir). Ayarlar sabitlendi: σ 1,0, giriş 512, eşik 0,26 | `docs/veri_ayrim_protokolu.md` Sürüm 4 |
| S2 — Kamera testi (25.12) | 30 asıl kart × 3 ışık (37 / 137 / 185 lux): doğruluk **0,856** (hedef ≥ 0,90 ❌), yanlış kabul 3/45, yanlış ret 10/45; yarı çözünürlükte 0,633; uyarlama öncesi model 0,644 | `reports/S2_sonuc_ozeti.md` |
| Gerçek sac ön denemesi (25.12) | 6 parça, 12 yüzey; başarı ölçümü değil. Canlı model 6 hatalı yüzeyin 3'ünü reddetti, kutular gerçek hatanın yerini göstermiyor; paslı yüzeyler kaçtı | `reports/gercek_sac_on_deneme.md` |
| S3 — Resmi CPU hızı (**canlı model**, 25.12) | `baski2_v8s_640`, giriş 512, telefon kamerası (kare 504×720), GPU gizli, 5 dk: **11,8 FPS** (hedef ≥ 10 ✅), dakika bazında 10,7–13,2; ön işleme dahil kare süresi ort. 84,4 ms, p95 104,6 ms | `reports/S3_speed_cpu_baski2_v8s_640_512_20261225_154945.json` |
| S3 — GPU hızı (**canlı model**, 25.12) | RTX 4060 Laptop, aynı düzen, 5 dk: **21,4 FPS**, dakika bazında 15,2–29,6; işlem ort. 16,1 ms. Sınırlayan kameranın kare hızı, model değil | `reports/S3_speed_gpu0_baski2_v8s_640_512_20261225_155459.json` |
| S7b — Yeni Severstal testi | Birleşik model: doğruluk **0,929** (hedef ≥ 0,90 ✅; aynı veri setinden, gerçek kamera değil) | `reports/S8_birlesik_model.md` |
| S3 — CPU hızı (eski ayar, 19.12) | Birleşik model, **telefon kamerası** (1280×720, kırpılmış kare 504×720), GPU gizli (`cuda_available: false`), 5 dk: **13,3 FPS** (hedef ≥ 10 ✅), dakika bazında 13,2–13,3; çıkarım ort. 75,4 ms, p95 81,8 ms | `reports/S3_speed_cpu_birlesik_v8s_640_640_20261219_163530.json` |
| S3 — Önceki CPU ölçümü (dizüstü kamerası) | 17.12: 12,2 FPS, 1280×720. Not: GPU gizleme Windows'ta çalışmıyordu (`CUDA_VISIBLE_DEVICES=""`), kayıtta `cuda_available: true`; çıkarım yine CPU'daydı (cihaz `cpu`, ~82 ms). 19.12'de `-1` ile düzeltildi ve testi eklendi | `reports/S3_speed_cpu_birlesik_v8s_640_640_20261217_002146.json` |
| İlk kalibrasyon denemesi (6 eski kart) | Ön işleme olmadan 6/6 KABUL: hatalıların hiçbiri bulunmadı, ama aynı kartların dijital halleri doğru. Neden baskı nokta deseni + telefon keskinleştirmesi. Kart kırpma + gri + yumuşatma eklendi; σ taramasında sonuç kararsız (3–5/6), geçici σ = 1,0. Daha çok kalibrasyon karesi gerekli | `visqc/preprocess.py`, `docs/veri_ayrim_protokolu.md` |
| Kamera düzeneği | Telefon arka kamerası (Windows "Mobil cihazlar"), kartın 20–25 cm üstünde, gri fon; dikey görüntünün siyah şeritleri `camera.crop` ile kırpılıyor | `configs/default.yaml`, `docs/olcum_senaryolari.md` |
| S3 — GPU hızı (ön) | v8n, RTX 4060: 92,7 FPS (diskteki karelerle, 30 sn) | `reports/S3_speed_gpu0_…` |
| Darboğaz analizi | DirectShow kamerayı 10 FPS'e sınırlıyordu → MSMF + ayrı okuma iş parçacığı | `reports/S6_model_karsilastirma.md` |
| S6 — Model karşılaştırması | v8n ↔ v8s (doğruluk, hata türleri, CPU hızı) | `reports/S6_model_karsilastirma.md` |
| Baskı kartları | 50 kart: S2 için 15+15, S5 için 10+10. Hatalı kartlar NEU **test** bölümünden, sağlamlar Severstal'den (30 aday gözle elendi, gerekçeli). 16.12'de yenilendi ve 19.12'de kalın kâğıda basıldı; eski setin yalnızca 1. sayfası kurulum denemesi için basıldı (arkası "D") | `print_cards/kartlar.pdf`, `kart_listesi.csv`, `ok_eleme.csv` |
| Eski kartlarla dijital ön kontrol (bağımsız test değil) | v8s: doğruluk **0,92**, kaçırılan hatalı kart 0, yanlış ret 4 (v8n: 0,86) | `reports/S2dijital_parts_neu_v8s_640_…md` |

## Hocanın ilerleme maili sonrası istekleri (final teslimine kadar)

| İstek | Nasıl karşılanacak | Durum |
|---|---|---|
| Kâğıt baskı sınırlılığını raporda yaz | Sınırlılıklar bölümü | Rapor yazımında |
| Mümkünse birkaç gerçek metal numuneyle karşılaştırmalı deney (hoca AKİTEK imkânlarını önerdi) | Aynı sacdan sağlam + hatalı numune, kartlarla aynı ışık koşulları | Hocayla görüşülecek |
| Sağlam/hatalı görüntülerin farklı veri setinden gelmesinin etkisini tartış | Ek deney: sağlam ve hatalı görüntülerin ikisi de Severstal'den | Ölçüldü: eski model 0,58; Severstal eklenerek eğitilen model yeni testte 0,93 (`reports/S8_birlesik_model.md`); metal deneyi bekliyor |
| Model seçiminde kullanılmamış bağımsız veriyle doğrulama | Aynı Severstal deneyi + gerçek metal numuneler | Ölçüldü: eski model 0,58; Severstal eklenerek eğitilen model yeni testte 0,93 (`reports/S8_birlesik_model.md`); metal deneyi bekliyor |
| Çatlak (crazing) başarımının düşük olma nedenleri | Kaçırma/yanlış tespit, kutu boyutu ve kontrast analizi, örnek görseller | Yapıldı: `reports/S7_bagimsiz_dogrulama_ve_hata_analizi.md` |
| Aydınlatmayı mümkünse lux ile ölç, çözünürlükle birlikte karşılaştır | Her koşulda kart konumunda lux ölçümü; lux × çözünürlük tablosu | Yapıldı: `reports/S2_sonuc_ozeti.md` |
| Deney sonuçları, hata analizi ve görsel kanıtlar raporda olsun | Tablolar, karışıklık matrisi, örnek doğru/yanlış görüntüler | Rapor yazımında |

## Kalan işler

### Emin — fiziksel
1–3. ~~Kart baskısı ve S2 çekimi (3 ışık)~~ — 25.12'de bitti.

### Yazılım / ölçüm (çekimden sonra)
4. ~~S2 sonuçları~~ — 25.12'de çıkarıldı.
5. ~~S3 GPU ölçümü~~ — 25.12'de yapıldı.
6. S4: canlı uygulamada 100 parça yerleştirme (parça tespiti + tek kayıt doğrulaması).
7. S5: 20 kartlık (S5 seti) final demo provası, hedef ≥ 17 doğru.
8. ~~Gerçek metal ön denemesi~~ — 25.12'de yapıldı.

### Literatür ve panel (Mehmet'ten devralındı — Emin + Claude)
9. Literatür taraması: **en az 10 IEEE formatlı kaynak** (NEU-DET, YOLO, yüzey hata tespiti, endüstriyel görüntü işleme). Her kaynak gerçek ve erişilebilir olmalı (DOI/bağlantı doğrulanır).
10. Panel testi ve ekran görüntüleri (Streamlit paneli, örnek muayene kayıtlarıyla).

### Rapor ve teslim (≈ 20–29.12)
11. Lisans bölümü: NEU-DET (akademik), Severstal (Kaggle yarışma kuralları), Ultralytics YOLOv8 (AGPL-3.0).
12. Rapor: giriş, literatür, yöntem (veri ayrımı, karar kuralı), deneyler S1–S6, araştırma sorusu cevabı, sınırlılıklar (kâğıt ≠ metal, zayıf sınıflar), sonuç. "Yeni algoritma" iddiası yok.
13. Demo hazırlığı ve teslim: **30.12.2026**.
