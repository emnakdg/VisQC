# Kaynakça ve literatür özeti (taslak, 10.12.2026)

Tüm dergi/konferans kaynaklarının başlık, yazar, cilt, sayı ve sayfa bilgileri **Crossref kaydından DOI ile doğrulandı**.
DOI'si olmayan 3 kaynak (arXiv makalesi, yazılım, veri seti) resmi sayfalarından kontrol edildi.
Numaralar, raporda ilk atıf sırasına göre yeniden düzenlenebilir.

## IEEE formatında kaynakça

**Alan taramaları (yüzey hatası tespiti)**

[1] Q. Luo, X. Fang, L. Liu, C. Yang, and Y. Sun, "Automated visual defect detection for flat steel surface: A survey," *IEEE Trans. Instrum. Meas.*, vol. 69, no. 3, pp. 626–644, Mar. 2020, doi: 10.1109/TIM.2019.2963555.

[2] X. Wen, J. Shan, Y. He, and K. Song, "Steel surface defect recognition: A survey," *Coatings*, vol. 13, no. 1, Art. no. 17, 2023, doi: 10.3390/coatings13010017.

[3] T. Czimmermann, G. Ciuti, M. Milazzo, M. Chiurazzi, S. Roccella, C. M. Oddo, and P. Dario, "Visual-based defect detection and classification approaches for industrial applications—A survey," *Sensors*, vol. 20, no. 5, Art. no. 1459, Mar. 2020, doi: 10.3390/s20051459.

**Veri setleri**

[4] K. Song and Y. Yan, "A noise robust method based on completed local binary patterns for hot-rolled steel strip surface defects," *Appl. Surf. Sci.*, vol. 285, pp. 858–864, Nov. 2013, doi: 10.1016/j.apsusc.2013.09.002.

[5] Y. He, K. Song, Q. Meng, and Y. Yan, "An end-to-end steel surface defect detection approach via fusing multiple hierarchical features," *IEEE Trans. Instrum. Meas.*, vol. 69, no. 4, pp. 1493–1504, Apr. 2020, doi: 10.1109/TIM.2019.2915404.

[6] Severstal, "Severstal: Steel defect detection," Kaggle competition, 2019. [Online]. Available: https://www.kaggle.com/competitions/severstal-steel-defect-detection

**Nesne tespiti ve YOLO**

[7] J. Redmon, S. Divvala, R. Girshick, and A. Farhadi, "You only look once: Unified, real-time object detection," in *Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR)*, Las Vegas, NV, USA, 2016, pp. 779–788, doi: 10.1109/CVPR.2016.91.

[8] S. Ren, K. He, R. Girshick, and J. Sun, "Faster R-CNN: Towards real-time object detection with region proposal networks," *IEEE Trans. Pattern Anal. Mach. Intell.*, vol. 39, no. 6, pp. 1137–1149, Jun. 2017, doi: 10.1109/TPAMI.2016.2577031.

[9] J. Terven, D.-M. Córdova-Esparza, and J.-A. Romero-González, "A comprehensive review of YOLO architectures in computer vision: From YOLOv1 to YOLOv8 and YOLO-NAS," *Mach. Learn. Knowl. Extr.*, vol. 5, no. 4, pp. 1680–1716, Nov. 2023, doi: 10.3390/make5040083.

[10] G. Jocher, A. Chaurasia, and J. Qiu, "Ultralytics YOLOv8," 2023. [Online]. Available: https://github.com/ultralytics/ultralytics (AGPL-3.0 lisansı).

**NEU-DET üzerinde YOLO tabanlı çalışmalar (karşılaştırma için)**

[11] L. Liu, J. Wang, and J. Liu, "YOLO-KD: An improved YOLOv8 algorithm for strip steel surface defect detection," *IEEE Access*, vol. 13, pp. 173790–173804, 2025, doi: 10.1109/ACCESS.2025.3617474.

[12] Y. Chu, X. Yu, and X. Rong, "A lightweight strip steel surface defect detection network based on improved YOLOv8," *Sensors*, vol. 24, no. 19, Art. no. 6495, Oct. 2024, doi: 10.3390/s24196495.

[13] D. Tabernik, S. Šela, J. Skvarč, and D. Skočaj, "Segmentation-based deep-learning approach for surface-defect detection," *J. Intell. Manuf.*, vol. 31, no. 3, pp. 759–776, Mar. 2020, doi: 10.1007/s10845-019-01476-x.

**Değerlendirme yöntemi, veri sızıntısı ve dayanıklılık**

[14] M. Everingham, L. Van Gool, C. K. I. Williams, J. Winn, and A. Zisserman, "The PASCAL visual object classes (VOC) challenge," *Int. J. Comput. Vis.*, vol. 88, no. 2, pp. 303–338, Jun. 2010, doi: 10.1007/s11263-009-0275-4.

[15] T.-Y. Lin *et al.*, "Microsoft COCO: Common objects in context," in *Computer Vision – ECCV 2014* (Lecture Notes in Computer Science, vol. 8693). Cham, Switzerland: Springer, 2014, pp. 740–755, doi: 10.1007/978-3-319-10602-1_48.

[16] S. Kaufman, S. Rosset, C. Perlich, and O. Stitelman, "Leakage in data mining: Formulation, detection, and avoidance," *ACM Trans. Knowl. Discov. Data*, vol. 6, no. 4, pp. 1–21, Dec. 2012, doi: 10.1145/2382577.2382579.

[17] D. Hendrycks and T. Dietterich, "Benchmarking neural network robustness to common corruptions and perturbations," in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2019. [Online]. Available: https://arxiv.org/abs/1903.12261

## Literatür özeti (rapordaki "İlgili çalışmalar" bölümü için taslak)

**Görsel yüzey hatası tespiti.** Yassı çelik üretiminde yüzey hatalarının görüntü işleme ile otomatik tespiti uzun süredir çalışılan bir konudur. Taramalar, alanın el yapımı doku özniteliklerinden (ör. yerel ikili örüntüler) derin öğrenme tabanlı yöntemlere kaydığını göstermektedir [1]–[3]. Czimmermann ve diğerleri [3], endüstriyel uygulamalarda aydınlatma ve kamera düzeneğinin en az algoritma kadar belirleyici olduğunu vurgular; bu da projemizin araştırma sorusunun dayanağıdır.

**Veri setleri.** NEU yüzey hatası veri seti, sıcak haddelenmiş çelik şeritteki altı hata türü için 1.800 gri tonlu görüntü içerir [4]. Hata konumlarını kutu etiketleriyle veren NEU-DET sürümü tespit (detection) problemi için yaygın bir kıyas noktasıdır [5]. Severstal veri seti [6], üretim hattı kamerasından alınmış daha büyük bir çelik yüzey görüntü kümesidir; bu projede yalnızca hatasız örnekleri "sağlam numune" kartları üretmek için kullanılmıştır.

**Nesne tespiti.** İki aşamalı yöntemler (Faster R-CNN [8]) yüksek doğruluk sağlarken, tek aşamalı YOLO ailesi [7] görüntüyü tek geçişte işleyerek gerçek zamanlı çalışmaya uygundur. Terven ve diğerleri [9], YOLOv1'den YOLOv8'e kadarki mimari değişiklikleri karşılaştırmalı olarak özetler. Projede, hazır ve açık kaynaklı Ultralytics YOLOv8 uygulaması [10] kullanılmış; yeni bir algoritma önerilmemiştir.

**NEU-DET üzerinde YOLO.** Son çalışmalar YOLOv8'in değiştirilmiş sürümleriyle NEU-DET'te sonuçları iyileştirmeye odaklanmaktadır. Örneğin YOLO-KD [11], NEU-DET'te %77,5 mAP@0.5 bildirmektedir; Chu ve diğerleri [12] ise daha hafif bir YOLOv8 türeviyle hesaplama yükünü azaltmayı hedefler. Projemizdeki değiştirilmemiş YOLOv8s'in 0,751 test mAP@0.5 değeri bu aralıktadır. Ancak sonuçlar farklı veri bölümleri kullandığından doğrudan karşılaştırılamaz. Tabernik ve diğerleri [13], az sayıda hatalı örnekle eğitimin endüstride gerçekçi bir kısıt olduğunu gösterir.

**Değerlendirme ve güvenilirlik.** mAP ölçütü PASCAL VOC [14] ve COCO [15] değerlendirme protokollerine dayanır; projede ikisi birlikte (mAP@0.5 ve mAP@0.5:0.95) raporlanmıştır. Eğitim ve test verisi arasında kopya ya da çok benzer örnek bulunması, başarımı olduğundan yüksek gösterir; bu "veri sızıntısı" sorunu Kaufman ve diğerleri [16] tarafından tanımlanmıştır ve projede kopya denetimli gruplu bölme ile önlenmiştir. Hendrycks ve Dietterich [17], derin ağların bulanıklık, parlaklık ve gürültü gibi sıradan bozulmalara karşı belirgin biçimde hassas olduğunu göstermiştir. Bu bulgu, gerçek kamera görüntülerinde aydınlatma ve çözünürlük etkisini ölçen S2 deneyinin gerekçesidir.

## Not
- [11] için %77,5 değeri makalenin özetinden alınmıştır; rapora girmeden önce tam metinden teyit edilmesi önerilir.
- Hoca "en az 10 yayın" istedi: [6] (veri seti) ve [10] (yazılım) yayın sayılmasa bile 15 hakemli yayın var.
