# S2 — Kamera testi sonucu (25.12.2026)

30 asıl kart (15 sağlam + 15 hatalı) × 3 ışık = 90 kare. Model `baski2_v8s_640`, giriş 512, eşik 0,26; ayarlar 23.12'de
sabitlendi, çekimden sonra değiştirilmedi. Tek kare = tek karar (canlı sistem 5 kareye bakar).
Sızıntı kontrolü: kart kaynakları ile eğitim/doğrulama arasında eşleşme yok.

**%90 doğruluk hedefi sağlanmadı: 77/90 = 0,856** (%95 GA 0,77–0,91; kareler aynı 30 karttan geldiği için gerçek belirsizlik daha büyük).
Kesinlik 0,808, duyarlılık 0,933, F1 0,866; yanlış kabul 3/45, yanlış ret 10/45.

## Işık × çözünürlük (doğruluk; yanlış kabul / yanlış ret)

| Işık | Lux | 504×720 | 252×360 |
|---|---|---|---|
| Gün ışığı (L0_gun) | 137 | 0,867 (1 / 3) | 0,633 (2 / 9) |
| Gün ışığı + tavan (L1_gun_tavan) | 185 | 0,800 (1 / 5) | 0,633 (2 / 9) |
| Yalnızca tavan (L2_oda) | 37 | 0,900 (1 / 2) | 0,633 (4 / 7) |
| Toplam | — | **0,856** (3 / 10) | **0,633** (8 / 25) |

- **Çözünürlük etkisi büyük:** Yarıya inince doğruluk 0,86'dan 0,63'e düşüyor, düşüşün çoğu sağlam kartların reddi.
- **Işık etkisi gösterilemedi:** Fark koşul başına en çok 3 kart; 30 kartla rastlantıdan ayırt edilemez.
  L1_gun_tavan diğer iki ışığın karışımıdır. Lux, L0 ve L1'de yalnızca çekim sonunda, L2'de başta ve sonda ölçüldü.

## Hatalı 13 karar (`gorseller/s2_yanlis_kararlar.png`)

- Yanlış ret 10: 4'ü kartın üstündeki yatay baskı çizgilerine kutu (OK-04 ×2, OK-09, OK-12); 3'ü kaba dokunun tümünü hata sayma
  (OK-08 ×2, OK-15); 3'ü "sağlam" etiketli Severstal görüntüsündeki gözle görülen iz (OK-02 ×2, OK-06).
  Gruplama gözledir.
- Yanlış kabul 3: hepsi düşük kontrastlı "kalıntı" (NOK-02, NOK-11 ×2).

## Uyarlama öncesi modelle karşılaştırma (aynı 90 kare)

| Model | Doğruluk | Yanlış kabul | Yanlış ret |
|---|---|---|---|
| Uyarlama öncesi `birlesik_v8s_640` (640, eşik 0,21) | 0,644 | 26/45 | 6/45 |
| **Uyarlanmış `baski2_v8s_640` (512, eşik 0,26)** | **0,856** | **3/45** | 10/45 |

Bu karşılaştırma asıl sonuç görüldükten sonra eklendi. Eski model kendi eski eşiğiyle, ama yeni kart kırpmasıyla çalıştırıldı.

## Sınırlılıklar
Kâğıt baskı gerçek metal değildir. Sağlam kartlar Severstal'den, hatalılar NEU-DET'ten geldiği için ayrımın bir bölümü veri seti
farkından kaynaklanabilir. Hatalı kartların kaynakları S1 test bölümündedir.
