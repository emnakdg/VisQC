# Birleşik model: NEU-DET + Severstal ile yeniden eğitim (17.12.2026)

## Eğitim verisi
NEU-DET eğitim bölümü (1.260) + Severstal 1.500 hatalı ve 1.500 sağlam kırpıntı = 4.260 görüntü. Doğrulama: 180 NEU + 200 + 200.
Severstal hataları tek bir 7. sınıftır (severstal_defect). S7 testi ve kartlardaki görüntüler ile bunlara çok benzeyenler
kullanılmadı. YOLOv8s, 640 px, 50 epoch, seed 42 (eski model: 1.260 görüntü, 100 epoch).

## Sonuçlar

| Ölçüt | Eski model | Birleşik model |
|---|---|---|
| NEU-DET test mAP@0.5 (S1) | 0,751 | **0,763** |
| NEU-DET test mAP@0.5:0.95 | 0,430 | **0,436** |
| Çatlak ağı AP@0.5 | 0,416 | **0,437** |
| S7 (1.000 görüntü), eşik 0,50 | 0,581 | **0,889** |
| **Yeni test S7b (1.000 görüntü), eşik 0,50** | 0,549 | **0,874** |
| **Yeni test S7b, doğrulamada seçilen eşik** | 0,575 (0,43) | **0,929** (0,21) |

## Yeni test (S7b) ayrıntısı, birleşik model

| Eşik | Doğruluk (%95 GA) | Kesinlik | Duyarlılık | F1 | Yanlış kabul | Yanlış ret |
|---|---|---|---|---|---|---|
| 0,50 (eski ayar) | 0,874 (0,852–0,893) | 0,968 | 0,774 | 0,860 | 113 / 500 | 13 / 500 |
| **0,21 (doğrulamada seçildi)** | **0,929 (0,911–0,943)** | 0,915 | 0,946 | 0,930 | **27 / 500** | 44 / 500 |

Çatlaklı 60 NEU test görüntüsünde RED sayısı: eski model 37; birleşik model 0,50 eşiğinde 14, 0,21 eşiğinde **57**.

## Eşik nasıl seçildi?
S7'de birleşik modelin ayırma gücü yüksek (AUC 0,98) ama 0,50 eşiğinde kaçırması fazlaydı. Eşik değiştirme fikri bu gözlemden
doğdu. Bu yüzden S7 nihai sonuç sayılmadı: eşik, önceden yazılan bir kuralla yalnızca doğrulama verisinde seçildi ve
daha önce hiçbir aşamada kullanılmamış 500 sağlam + 500 hatalı görüntüde bir kez ölçüldü (S7b). Aynı kural eski modele de uygulandı.

## CPU hızı (S3, canlı ayarlarla)
i7-13700H, GPU kapalı, dizüstü kamerası 1280×720, 300 sn, 3.661 kare: **12,2 FPS** (hedef ≥ 10). Dakika bazında
12,2 / 11,5 / 13,0 / 12,3 / 12,0. Çıkarım ort. 81,9 ms, p95 90,5 ms.
Kamera bu ölçümde yaklaşık 20 FPS verdi (10.12'deki ölçümde yaklaşık 30); sınırlayan yine model oldu.
Rapor: `S3_speed_cpu_birlesik_v8s_640_640_20261217_002146.json`

## Sınırlılıklar
- S7b görüntüleri yeni olsa da eğitimdeki Severstal görüntüleriyle **aynı veri setinden** gelir. Sonuç, başka bir fabrika,
  kamera ya da gerçek metal numune için aynı başarıyı göstermez.
- Hangi görüntülerin aynı sac rulosundan geldiği bilinmiyor; yalnızca görsel benzerlik elendi.
- NEU-DET test sonucu ile çatlaktaki RED sayıları daha önce de incelenmiş görüntülerdendir.
- İki model farklı veri miktarı ve epoch sayısıyla eğitildi; iyileşme yalnızca sağlam görüntülere ya da yalnızca Severstal
  hatalarına bağlanamaz.
- NEU çatlak kutularının konumu hâlâ zayıf (126 kutudan 41'i bulundu; eski modelde 47). İyileşen, parça kararıdır.

## Tekrar üretme
```
python scripts/prepare_combined.py
python scripts/train.py --data data/neu_severstal/data.yaml --model yolov8s.pt --name birlesik_v8s_640 --epochs 50 --patience 15
python scripts/evaluate_fresh.py --device 0
```
