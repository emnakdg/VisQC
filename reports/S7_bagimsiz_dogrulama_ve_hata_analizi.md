# Bağımsız doğrulama, veri kaynağı etkisi ve çatlak hata analizi

Model: YOLOv8s (karşılaştırma: YOLOv8n). Karar eşiği 0,50; bu deneylerden önce sabitti, sonuçlara göre değiştirilmedi.

## 1. Bağımsız doğrulama: sağlam ve hatalı görüntüler aynı kaynaktan (S7)

Severstal'in etiketli görüntülerinden rastgele 500 sağlam ve 500 hatalı 256×256 kırpıntı alındı (tohum 77).
Kartlarda kullanılan görüntüler hariç tutuldu, gözle eleme yapılmadı. Bu örnekler eğitimde ve model seçiminde kullanılmadı.

| Ölçüt | YOLOv8s | YOLOv8n |
|---|---|---|
| Doğruluk | **0,581** | 0,556 |
| Kesinlik | 0,598 | 0,594 |
| Duyarlılık | 0,494 | 0,354 |
| F1 | 0,541 | 0,444 |
| Yanlış kabul (500 hatalıda) | 253 | 323 |
| Yanlış ret (500 sağlamda) | 166 | 121 |
| Ayırma gücü (AUC; 0,5 = rastgele) | 0,626 | 0,649 |

**≥ 0,90 doğruluk hedefi bağımsız veride sağlanmadı.** Örnekler: `gorseller/severstal_ornekler.png`
(yeşil çizgi: veri setinin hata etiketi; her gruptan rastgele 7 örnek).

## 2. Veri kaynağının etkisi

Aynı model (YOLOv8s) ve aynı eşikle:

| Test | Hatalı görüntü | Sağlam görüntü | Doğruluk |
|---|---|---|---|
| Ön kontrol kartları (50) | NEU-DET | Severstal, **gözle elenmiş** | 0,92 |
| Farklı kaynak, elemesiz | NEU-DET test (360) | Severstal (500) | 0,79* |
| Aynı kaynak, elemesiz | Severstal (500) | Severstal (500) | 0,58 |

\* Dengeli doğruluk: NEU-DET duyarlılığı 0,908 ile sağlamı kabul oranı 0,668'in ortalaması.

- 0,92 değeri iki nedenle yüksekti: sağlam kartlar gözle temizlenmişti ve hatalı kartlar modelin eğitildiği veri setindendi.
- Sağlam görüntüler aynı kalıp yalnızca hatalıların kaynağı değişince AUC 0,87'den 0,63'e düşüyor.
- Kaynaklar, hataya bakılmadan da kısmen ayırt edilebiliyor: yalnızca ortalama parlaklık NEU-DET ile sağlam Severstal'i
  0,75 AUC ile ayırırken, Severstal'in kendi sağlam ve hatalılarını ayıramıyor (0,54).
- Düşüşün ne kadarının kaynak farkından, ne kadarının hata türlerinin farklı ve küçük olmasından (kırpıntının medyan
  %8'i) geldiği bu deneyle ayrılamaz. Aynı sacdan sağlam ve hatalı metal numune deneyi bu soruya daha temiz yanıt verir.
- Severstal'in "sağlam" etiketli bazı görüntülerinde gözle görülür iz var; yanlış retlerin bir bölümü etiket tanımından
  kaynaklanıyor olabilir.

## 3. Çatlak ağı (crazing) başarımı neden düşük?

NEU-DET test bölümü, güven ≥ 0,25, eşleşme için IoU ≥ 0,50:

| Sınıf | Gerçek kutu | Bulunan | Konum hatası | Hiç bulunmayan | Kontrast (medyan) | RED kararı (60 görüntü) |
|---|---|---|---|---|---|---|
| **Çatlak ağı** | 126 | **47 (%37)** | **59** | 20 | **0,27** | **37** |
| Haddeleme izi | 134 | 89 (%66) | 36 | 9 | 0,40 | 55 |
| Kalıntı | 222 | 177 (%80) | 26 | 19 | 0,57 | 60 |
| Oyuklu yüzey** | 88 | 67 (%76) | 18 | 2 | 0,71 | 55 |
| Yama | 186 | 168 (%90) | 11 | 7 | 1,69 | 60 |
| Çizik | 101 | 96 (%95) | 5 | 0 | 2,21 | 60 |

\** Oyuklu yüzeyde 1 kutu başka sınıf olarak bulundu. Konum hatası: doğru sınıfta tespit var, ancak IoU 0,10–0,50 arasında.
Kontrast: kutu içi ile kutusuz zemin ortalamalarının farkı / zeminin standart sapması.

1. **Asıl sorun konum:** Bulunamayan 79 çatlak kutusunun 59'unda (%75) model aynı yerde çatlak görüyor ama kutu yeterince
   örtüşmüyor. IoU sınırı 0,30 olsa bulunan kutu 47'den 77'ye çıkıyor.
2. **Sınırlar belirsiz:** Çatlak ağı yüzeye yayılıyor, net bir kenarı yok. Etiket kutularının nerede başlayıp bittiği de
   görsellerde belirgin değil (`gorseller/catlak_ornekler.png`; yeşil: etiket, kırmızı: model, ada göre ilk 8 görüntü).
3. **En düşük kontrast bu sınıfta:** 0,27. Ancak sınıf içinde bulunan (0,28) ve kaçan (0,26) kutular arasında belirgin fark
   yok; kontrast sınıflar arası farkla uyumlu, tek başına açıklama değil.
4. **Başka sınıfla karışmıyor:** Sınıf karışıklığı 0.
5. **Parça kararına etkisi:** 60 çatlaklı görüntünün 23'ü KABUL ediliyor. Yani sorun yalnızca mAP ölçütünden kaynaklanmıyor;
   modelin güveni de bu sınıfta düşük.

Bunlar gözleme dayalı bulgulardır; nedenler ayrı bir eğitim deneyiyle sınanmadı.

## Tekrar üretme

```
python scripts/evaluate_severstal.py --n 500 --device 0
python scripts/analyze_errors.py --device 0
```
