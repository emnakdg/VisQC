# Veri Ayrım Protokolü

VisQC · Sürüm 4 · 23 Aralık 2026 (ilk sürüm: 8 Aralık 2026)
Amaç: Model başarımının, modelin eğitimde hiç görmediği verilerle ve sızıntı olmadan ölçülmesini güvence altına almak.

## 1. Veri kaynakları

| Küme | Kaynak | Kullanım | Not |
|---|---|---|---|
| **D1 — NEU-DET** | Northeastern University sıcak haddelenmiş çelik yüzey hatası veri seti; 6 sınıf × 300 görüntü (200×200 px, gri), Pascal VOC kutu etiketli | Eğitim, doğrulama, test (S1) | Akademik amaçla dağıtılır |
| **D2 — Gerçek görüntüler** | Kendi USB kameramızla çekilen sağlam (OK) ve hatalı (NOK) parça/numune görüntüleri, 3 aydınlatma koşulu | **Yalnızca test** (S2, S5) | Eğitimde ve eşik ayarında kullanılmaz |

NEU-DET yalnızca hatalı görüntü içerir; sağlam/hatalı ayrımı (yanlış kabul / yanlış ret) bu nedenle D2 ile ölçülür.

## 2. D1 bölme kuralları

1. İndirilen paketteki hazır train/validation ayrımı **kullanılmaz**; tüm görüntüler tek havuzda toplanır.
2. **Kopya gruplama:** Her görüntü için piksel MD5 (birebir kopya) ve doku imzası hesaplanır. Doku imzası:
   görüntü 100×100'e küçültülür, Gauss bulanıklığı (σ = 4) çıkarılarak aydınlatma eğimi atılır, kalan doku
   ayrıntısı birim vektöre çevrilir. İki görüntünün imzaları arasındaki normalize korelasyon **≥ 0,80** ise
   ya da MD5'leri aynıysa görüntüler aynı gruba alınır. Bir grup bütün olarak tek bir bölüme atanır.

   *Yöntem seçimi:* İlk denemede yaygın kullanılan 8×8 dHash yöntemi uygulandı. NEU-DET'in düz ve dokulu
   yüzeylerinde dHash, aydınlatma eğimi benzer olan farklı görüntülere aynı özeti verdi; zincirleme
   birleşmeyle 4 sınıftan 217 görüntülük sahte bir "kopya grubu" oluştu ve bölme dengesi bozuldu.
   Doku korelasyonuyla 1.800 görüntünün tüm çiftleri (≈1,6 milyon) karşılaştırıldığında birebir kopya
   1,00, bir şüpheli çift 0,83, diğer bütün çiftler 0,67'nin altında çıktı. Eşik bu boşluğa göre 0,80
   seçildi.
3. **Katmanlı bölme:** Gruplar sınıf bazında, sabit tohumla (`seed = 42`) karıştırılır ve
   **%70 eğitim / %10 doğrulama / %20 test** oranında atanır. Her sınıf her bölümde aynı oranda temsil edilir.
4. **Bölme sonrası denetim:** Bölümler arası birebir ve benzer kopya ayrıca aranır; sonuç
   `split_report.json → leakage` alanına yazılır. Sızıntı bulunursa betik hata koduyla biter ve eğitime geçilmez.
5. Bölme tekrarlanabilir: aynı kaynak + aynı tohum her zaman aynı bölmeyi verir. Her dosyanın bölümü
   `split_manifest.csv` dosyasında kayıtlıdır.

Komut: `python scripts/prepare_neu_det.py --src data/raw/NEU-DET --out data/neu_det_yolo`

**Uygulama sonucu (10.12.2026):** 1.800 görüntü → 1.798 grup. Kopya grupları: `patches_101` = `patches_105`
(birebir aynı) ve `inclusion_188` ~ `inclusion_210` (korelasyon 0,83). Bölme her sınıf için 210 / 30 / 60,
toplam 1.260 / 180 / 360. Bölümler arası birebir ya da benzer kopya: **yok**.

## 3. Bölümlerin kullanım kuralları

| Bölüm | Kullanılabilir | Kullanılamaz |
|---|---|---|
| Eğitim (%70) | Ağırlık güncelleme, veri artırma | — |
| Doğrulama (%10) | Erken durdurma, en iyi ağırlığın seçimi, model/hiperparametre karşılaştırması | Nihai başarım raporu |
| Test (%20) | **Yalnızca nihai ölçüm**, her model için bir kez | Eşik ayarı, model seçimi, tekrar tekrar deneme |
| D2 gerçek görüntüler | Yalnızca S2/S5 testleri | Eğitim, ince ayar, eşik ayarı |

- Karar eşikleri (`defect_conf = 0,26`; 23.12.2026'ya kadar 0,21, 17.12.2026'ya kadar 0,50; `frames_per_part = 5`, `min_defect_frames = 2`) **teste başlamadan önce**
  sabitlenir ve `configs/default.yaml` dosyasında kayıtlıdır. Değiştirilirse yeni sürüm olarak raporlanır ve
  test yeniden yapılır.
- Gerçek görüntülerle ince ayar (fine-tuning) yapılmasına karar verilirse, ince ayar için **ayrı parçalar**
  çekilir; test parçaları ince ayarda kullanılmaz ve parça kimlikleri bu ayrımı gösterir.

**Protokolden sapma (16.12.2026):** YOLOv8n ve YOLOv8s'in doğrulama mAP@0.5 değerleri neredeyse eşitti
(0,738 ve 0,737). YOLOv8s seçilirken test bölümü sonuçlarına ve bu bölümden alınan ön kontrol kartlarına da
bakıldı. Bu nedenle test sonucu (0,751) ve ön kontrol doğruluğu (0,92) hafif iyimser olabilir; raporda sınırlılık
olarak belirtilecektir. Önlem olarak kamera testi için yeni kart seti hazırlandı (bkz. bölüm 4).

**Sürüm 3 (17.12.2026):** Canlı model, NEU-DET ve Severstal ile eğitilen `birlesik_v8s_640` oldu. `defect_conf` 0,50'den
0,21'e alındı; değer yalnızca doğrulama verisinde seçildi ve kullanılmamış 1.000 görüntüde ölçüldü
(`reports/S8_birlesik_model.md`). Kartların kaynak görüntüleri yeni eğitime girmedi. Bu ayar kart çekiminden önce sabitlendi.

**Sürüm 4 (23.12.2026) — kameraya uyarlama:** Kalibrasyon kartlarının kamera görüntüsünde `birlesik_v8s_640` hatalı ile
sağlamı ayıramadı (gündüz çekiminde AUC ≈ 0,5) ve hiçbir ön işleme ayarı bunu düzeltmedi. Model, eğitim görüntülerinin
"basılıp telefonla çekilmiş" benzetimiyle ek eğitildi (`scripts/prepare_print_sim.py` → `baski2_v8s_640`).
- Eğitime NEU test görüntüsü ve kart fotoğrafı girmedi; S1 bu yüzden sızıntısızdır. Fotoğraflardan yalnızca baskı dokusu
  (9 sağlam S2 kalibrasyon kartı, iki ışık) ve ton eğrisi (30 S2 kalibrasyon kartı) alındı.
- Kalibrasyonun 30 S2 kartı "eğitim", 20 S5 kartı "ayar" rolündedir (`data/kalibrasyon/kart_kodlari.csv`). Model, σ = 1,0,
  giriş boyutu 512 ve `defect_conf = 0,26` ayar kartlarında seçildi. Aynı kartlar birden çok kararda kullanıldığı için
  buradaki doğruluk (≈ %94-95) iyimserdir ve **sonuç olarak raporlanmaz**.
- Asıl kartlarda (`print_cards/`) model çalıştırılmadı; ortak kaynak görüntü yok. Bu noktadan sonra model, eşik ve ön işleme
  değiştirilmez.

## 4. D2 gerçek görüntü kuralları

- Her görüntü **bağımsız bir parça yerleşimidir**; aynı parça aynı konumda iki kez çekilmez.
- Etiket (OK/NOK) çekim anında operatör tarafından verilir ve `data/real/manifest.csv` dosyasına yazılır
  (parça kimliği, aydınlatma, çözünürlük, zaman).
- Temsilî numune olarak NEU-DET görüntülerinin baskısı kullanılacaksa, baskılar **yalnızca test bölümündeki**
  görüntülerden seçilir (`split_manifest.csv` ile doğrulanır). Eğitim görüntülerinin baskısı kullanılmaz.
- **Kart seti (16.12.2026):** 25 hatalı kart NEU-DET test bölümünden, 25 sağlam kart Severstal veri setinin hatasız
  etiketli görüntülerinden alındı. Ön kontrolde kullanılan 50 kaynak görüntünün hiçbiri yeni sette yoktur. Yeni kartlarda
  model henüz çalıştırılmadı. Hatalı kartların kaynakları S1 test ölçümünde yer aldığından set tamamen bağımsız değildir.
- 60 sağlam aday, model çalıştırılmadan gözle incelendi; 30'u desenli sac ya da belirgin leke/hasar nedeniyle elendi
  (`print_cards/ok_eleme.csv`).
- **Sınırlılık:** Sağlam ve hatalı kartlar farklı veri setlerinden gelir; sonuçlar hatanın yanında veri seti farkından da
  etkilenebilir.
- **Kalibrasyon kartları (19.12.2026):** Eski (ön kontrol) setin kartları yalnızca kurulum ve ön işleme ayarı için
  kullanılır; arkalarına "D" yazılır, kayıtları `--lighting DENEME` ya da `data/kalibrasyon/` altında tutulur ve S2/S5
  sonuçlarına girmez. Asıl setle ortak kaynakları yoktur.
- **Ön işleme (19.12.2026):** İlk denemede model 6 kalibrasyon kartının hepsine KABUL verdi; aynı kartların dijital
  hallerinde hatalı üç kartı da buluyordu. Neden: baskıdaki yazıcı nokta deseni ve telefonun keskinleştirmesi. Bu yüzden
  modelden önce kartın görüntü bölümüne kırpma, gri tona çevirme ve Gauss yumuşatma eklendi (`preprocess`,
  `visqc/preprocess.py`). Yumuşatma değeri yalnızca kalibrasyon kartlarında seçilir;
  asıl kartlar çekilmeden önce sabitlenir ve sonra değiştirilmez.
- D2 klasörünün D1 eğitim kümesiyle kopya içermediği denetlenir:
  `python scripts/check_leakage.py --extra data/real`

## 5. Kayıt ve izlenebilirlik

| Dosya | İçerik |
|---|---|
| `data/neu_det_yolo/split_report.json` | Tohum, oranlar, sınıf × bölüm sayıları, kopya grubu sayısı, sızıntı denetimi |
| `data/neu_det_yolo/split_manifest.csv` | Her görüntünün bölümü, grubu ve piksel MD5 değeri |
| `data/real/manifest.csv` | Gerçek görüntülerin etiketi, aydınlatma koşulu, çözünürlüğü, parça kimliği |
| `models/<ad>.json` | Modelin eğitildiği veri, tohum, sistem bilgisi |
