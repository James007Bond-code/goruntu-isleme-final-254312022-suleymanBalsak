# İlkin Urcan – 24 özniteliğin ayırt ediciliği, tekrar eden bilgi ve parlaklığa bağımlılık

**Kod:** `src/grup/ilkin.py` · **Tablolar:** `results/grup/ilkin_*.csv` · **Şekil:** `figures/grup/ilkin_oznitelikler.png`

Bu analiz kilitten sonra yapılmıştır (kilit commit'i `bc2895c`); yöntemi, ayarları ve kilitli tahminleri değiştirmez.

## Koddan çıkan bulgular
- Ortalama Fisher: doku > birinci derece > şekil (A: 2.16 / 1.06 / 0.13; B: 0.69 / 0.50 / 0.02). Şekil sekansları neredeyse hiç ayırmıyor.
- A ve B ilk-10 listelerinin 8'i ortak; sıralama uyumu Kendall τ = 0.37 (p = 0.011).
- En ayırt edici doku öznitelikleri (homogeneity, dissimilarity, energy, joint_entropy) çekirdek parlaklığıyla |ρ| ≈ 0.99 ilişkili → aslında parlaklığı ölçüyorlar.
- Bu yüzden kare başına min–maks/CLAHE normalizasyonu D07 başarısını düşürüyor (test BA A: 0.67 → 0.59).

## Tartışma soruları
1. Hangi öznitelik grubu (birinci derece, şekil, doku) sekansları en iyi ayırıyor? A ve B aynı öznitelikleri mi seçti?
2. Hangi öznitelikler birbirinin tekrarı (|ρ| ≥ 0.90)? Spearman ile erteleme seçimi nasıl değiştirdi?
3. Kare başına min–maks / CLAHE normalizasyonu neden başarıyı düşürdü? Hangi öznitelikler aslında parlaklığı ölçüyor?

## Gözlem ve yorum
1. **Öznitelik grupları.** Sekansları en iyi doku öznitelikleri ayırıyor (ortalama Fisher A'da 2.16, B'de 0.69), ardından birinci derece istatistikler geliyor. Şekil grubu neredeyse hiç ayırmıyor (0.13 / 0.02): iki sekansın çekirdekleri biçim olarak benzer. A ve B'nin ilk-10 listelerinin 8'i ortak ve sıralamalar anlamlı biçimde uyumlu (Kendall τ = 0.37, p = 0.011). Yani seçim, segmentasyon yönteminden büyük ölçüde bağımsız. A'da Fisher değerleri daha yüksek, çünkü A soluk çekirdekleri kaçırdığı için kalan çekirdekler sekanslar arasında daha belirgin farklı.
2. **Tekrar eden bilgi.** Geliştirme çekirdeklerinde |ρ| ≥ 0.90 olan 73 (A) ve 81 (B) öznitelik çifti var; 24 öznitelikten 14'ü ertelendi. Doku öznitelikleri kendi aralarında (contrast–dissimilarity–homogeneity–energy) ve birinci derece istatistiklerle (mean–median–entropy) güçlü biçimde ilişkili. Spearman ertelemesi olmasaydı ilk 10'u neredeyse aynı bilgiyi taşıyan doku öznitelikleri doldururdu; erteleme listeye şekil ve çarpıklık/basıklık gibi farklı bilgi taşıyan öznitelikleri getirdi.
3. **Parlaklık bağımlılığı.** En ayırt edici doku öznitelikleri (homogeneity, dissimilarity, energy, joint entropy) çekirdeğin ortalama parlaklığıyla |ρ| ≈ 0.99 ilişkili. Yoğunluk ortak sabit aralıkla nicemlendiği için parlak çekirdek daha çok gri düzeye yayılıyor ve GLCM değerleri parlaklığı izliyor. Sekans 01 çekirdekleri ortalama 2.6 kat daha parlak; ayırt edici bilginin büyük kısmı bu. Kare başına min–maks/CLAHE normalizasyonu bu farkı sildiği için D07 başarısı testte 0.67'den 0.59'a düştü. D15 (çekirdek içi normalize doku) de aynı nedenle zayıf (0.58).

## Önerilen çözüm / gelecek çalışma
- Parlaklıktan bağımsız doku için çekirdek içi z-skor sonrası GLCM ya da yerel ikili örüntü (LBP) gibi parlaklığa duyarsız doku ölçüleri.
- Sekans farkının mikroskop ayarı (parlaklık) mı, yoksa biyolojik fark mı olduğunu ayırmak için kare başına arka plan düzeltmesi (B3'teki arka plan öznitelikleri) ile birlikte değerlendirme.
- Tekrarı azaltmak için Spearman eşiğinin doğrulamada (0.80 / 0.90 / 0.95) seçilmesi.
