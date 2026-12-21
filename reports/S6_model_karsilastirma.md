# S6 — Model karşılaştırması (ön sonuç, ölçümler 10.12.2026)

İki model de aynı veri bölümüyle (seed 42), 100 epoch, 640 px, batch 16 ile eğitildi.
Kart ölçümü: aynı 50 kartın (25 sağlam / 25 hatalı) **dijital** hâli; baskı + kamera ölçümü henüz yapılmadı.
CPU ölçümü: i7-13700H, GPU kapalı, 1280×720 kareler (diskten), 60 sn — resmi 5 dakikalık kamera ölçümü değildir.

| Ölçüt | YOLOv8n | YOLOv8s | Hedef |
|---|---|---|---|
| Parametre | 3,0 M | 11,1 M | — |
| Test mAP@0.5 | 0,737 | **0,751** | ≥ 0,70 |
| Test mAP@0.5:0.95 | 0,421 | **0,430** | raporlanır |
| AP@0.5 çatlak ağı | 0,361 | **0,416** | — |
| AP@0.5 haddeleme izi | 0,599 | **0,631** | — |
| Kart doğruluğu (dijital) | 0,860 | **0,920** | ≥ 0,90 |
| Kart: yanlış kabul (kaçan hatalı) | 5 | **0** | — |
| Kart: yanlış ret | **2** | 4 | — |
| CPU FPS | **24,9** | 11,2 | ≥ 10 |
| CPU çıkarım ort. / p95 (ms) | **34 / 38** | 83 / 88 | — |

## Yorum
- v8s, hatalı parçaları kaçırmıyor (duyarlılık 1,00) ve %90 doğruluk hedefini dijital kartlarda geçiyor; v8n geçemiyor.
- Bedeli hız: v8s CPU'da v8n'in yarısından daha yavaştır. Kamerayla yapılan resmi 5 dakikalık ölçüm aşağıdadır (12,0 FPS). v8n için kamerayla 5 dakikalık ölçüm yapılmadı.
- **Sınırlılık:** Model seçiminde bu kartların ve test bölümünün sonuçlarına bakıldı. Bu yüzden v8s'in 0,92 değeri bağımsız bir test sonucu değildir. Kamera testi için farklı görüntülerden yeni kartlar hazırlandı.
- Sanayide yanlış kabul (hatalı parçanın geçmesi) yanlış retten daha pahalı olduğundan v8s'in hata profili tercih edilir.
- Ara seçenek olarak v8s'in 512 px girişle çalıştırılması S6'ya eklenebilir.

## İlk S3 ölçümü — YOLOv8s (10.12.2026 16:30)
Laptop kamerası (kaynak 0), 1280×720, GPU kapalı, 300 sn, 3.008 kare → **10,0 FPS** (hedef ≥ 10, payı yok).
Kare başı ortalama: kamera okuma 15,1 ms + çıkarım 84,7 ms (p95 90,5) = 99,7 ms.
Çıkarım süresi 1. dakikada 82,8 ms iken 4. dakikada 86,4 ms (ısınma etkisi).
Rapor: S3_speed_cpu_neu_v8s_640_640_20261210_163003.json

## Darboğaz analizi ve iyileştirme (10.12.2026)
İlk iki resmi ölçümde FPS tam 10,0 çıktı. İnceleme sonucu darboğazın model değil kamera sürücüsü olduğu anlaşıldı:
DirectShow (YUY2) bu dizüstü kamerayı 1280×720'de 10,2 FPS ile sınırlıyor; Media Foundation (MSMF) aynı
kamerada 30 FPS veriyor. Kamera artık MSMF ile ve ayrı bir iş parçacığında okunuyor (model çalışırken sıradaki
kare hazırlanır; her kare en fazla bir kez işlenir, eski kareler atlanır).

| Ölçüm (YOLOv8s, CPU, 1280×720, 300 sn) | Kamera sürücüsü | Okuma | FPS | Kamera bekleme | Çıkarım ort. / p95 |
|---|---|---|---|---|---|
| 16:30 | DirectShow | sıralı | 10,0 | 15,1 ms | 84,7 / 90,5 ms |
| 16:41 | DirectShow | ayrı iş parçacığı | 10,0 | 15,4 ms | 84,4 / 89,0 ms |
| **16:49 (resmi sonuç)** | **MSMF** | **ayrı iş parçacığı** | **12,0** | **0 ms** | **83,6 / 89,1 ms** |

Resmi sonucun dakika bazında FPS değerleri: 12,75 / 11,84 / 11,85 / 11,68 / 11,79 — en düşük dakika bile hedefin
%17 üzerinde. Artık sınır yalnızca modelin CPU çıkarım süresidir.
Rapor: S3_speed_cpu_neu_v8s_640_640_20261210_164902.json
