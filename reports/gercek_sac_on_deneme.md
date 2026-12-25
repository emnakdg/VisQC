# Gerçek sac ön denemesi (25.12.2026)

6 hurda sac parçası, iki yüz = 12 kare. Yalnızca tavan ışığı, 37 lux, kartlarla aynı düzenek ve aynı sabit ayarlar.
**Başarı ölçümü değildir:** örnek çok az, yalnızca 1 yüzey net sağlam. Amaç sistemin sınırını göstermektir.

Etiketler model çalıştırılmadan önce, fotoğraflara bakılarak Claude (yapay zekâ yardımcısı) tarafından verildi; uzman kontrolü yoktur.
Hatalı: 2, 5, 6, 7, 8, 11. Sağlam: 9 (kenar hasarı hariç). Kararsız (hesaba katılmaz): 1, 3, 4, 10, 12.

| Model | Hatalıya RED | Sağlama KABUL | 5 kararsızda RED |
|---|---|---|---|
| Canlı `baski2_v8s_640` | 3 / 6 (2, 7, 11) | 1 / 1 | 2 |
| Uyarlama öncesi `birlesik_v8s_640` | 5 / 6 (5 kaçtı) | 0 / 1 | 4 |

## Gözlemler (`gorseller/gercek_sac.png`; mavi: modele verilen bölge)
- **Doğru RED'ler hatanın bulunduğunu göstermez.** 7'de kutu sacın kenarında ve fonda, 2 ve 11'de bölgenin neredeyse tümünde.
  11'deki belirgin çizikler modele verilen bölgenin dışında kaldı.
- **Paslı 5 ve 6 kaçtı:** Güven 0,15'in altında. Eğitim verisinde pas sınıfı yok.
- **Kart bulma sac için uygun değil:** Üçgen ve kadrajdan taşan parçalarda bölge ya küçük kaldı ya fonu içerdi.
- Uyarlama öncesi model 12 yüzeyin 10'unu reddetti; yüksek yakalama ayırt etme değil, genel ret eğilimidir.

Sonuç: Sistem bu hâliyle gerçek sac denetiminde kullanılamaz. Gereken: o sacın kendi görüntüleriyle eğitim, parçaya uygun bölge
bulma, sabit ışık ve uzman etiketli yeterli sayıda sağlam + hatalı numune.
