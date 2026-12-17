# Süleyman Balsak – B (U-Net) ile A'nın (M5) segmentasyon ve sayım karşılaştırması; süre

**Kod:** `src/grup/suleyman.py` · **Tablolar:** `results/grup/suleyman_*.csv` · **Şekil:** `figures/grup/suleyman_karsilastirma.png`

Bu analiz kilitten sonra yapılmıştır (kilit commit'i `bc2895c`); yöntemi, ayarları ve kilitli tahminleri değiştirmez.

## Koddan çıkan bulgular
- Test MAE: A 2.85, B 2.24 (34 kare); B 17 karede daha iyi, 9 eşit, 8 karede A daha iyi; Wilcoxon p = 0.097 (test), 0.033 (doğrulama).
- Geliştirme bloğunda B'nin MAE'si 0.76 – U-Net bu kareleri eğitimde gördü; bu fark test başarısı sayılmaz.
- ST Dice: B ≈ 0.96–0.98, A ≈ 0.65–0.80; A'nın sekans 02'de zamanla düşüşü (şekil: suleyman_karsilastirma).
- Süre (test): A 456 ms/kare; B 274 ms/kare (U-Net çıkarımı 45 ms GPU + ortak son işlem 229 ms).

## Tartışma soruları
1. Aynı karelerde B'nin sayım hatası A'dan anlamlı olarak küçük mü (eşleştirilmiş test)?
2. Hangi blokta ve sekansta fark büyüyor? U-Net'in geliştirme blokta çok iyi olması aşırı uyum işareti mi?
3. B'nin süre avantajı nereden geliyor: çıkarım mı, son işlem mi?

## Gözlem ve yorum
1. **Eşleştirilmiş karşılaştırma.** Aynı 34 test karesinde B'nin sayım hatası daha küçük (MAE 2.24, A'da 2.85). B 17 karede daha iyi, A 8 karede. Ancak Wilcoxon testi testte sınırda kalıyor (p = 0.097). Doğrulamada fark anlamlı (p = 0.033). 34 karelik testte sayım üstünlüğünü kesin söylemek için örnek az; asıl güçlü fark piksel düzeyinde: ST Dice B'de 0.96, A'da 0.70.
2. **Blok ve sekans farkı.** Fark en çok sekans 02'de büyüyor (test MAE A 4.65, B 3.35). Sekans 01'de iki yöntem neredeyse eşit. B'nin geliştirme blokta MAE 0.76 olması U-Net'in bu kareleri eğitimde görmesinden kaynaklanıyor. Bu, test başarısı olarak raporlanamaz; doğrulama ve test değerleri birbirine yakın (1.25 / 2.24) olduğu için ciddi bir aşırı uyum işareti yok. B'nin sekans 02 test karelerinde sayımı sürekli fazla (yanlılık +3.35); sebebi bölünen çekirdekler.
3. **Süre.** B kare başına 274 ms, A 456 ms. U-Net çıkarımı GPU'da yalnızca 45 ms; sürenin büyük kısmı iki yöntemde de ortak son işlem, yani tam karede uzaklık dönüşümü ve watershed. A daha yavaş, çünkü maskesi parçalı ve watershed'e çok sayıda küçük bileşen giriyor.

## Önerilen çözüm / gelecek çalışma
- Ortak son işlem süreyi belirlediği için watershed yalnızca büyük (birleşmiş olma ihtimali yüksek) bileşenlere uygulanabilir. Bu, ms/kare değerini yarıya indirebilir.
- B'nin sekans 02'deki fazla sayımı için watershed işaretçi mesafesi (16 px) büyük çekirdeklere göre ölçeklenebilir, örneğin bileşen alanına bağlı bir minimum uzaklık kullanılabilir. Bu ayar test sonucuna göre değiştirilemeyeceği için bir sonraki çalışmada doğrulama bloğunda seçilmelidir.
