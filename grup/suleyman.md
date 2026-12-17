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
_(üye tarafından doldurulacak – her soru için 2–4 cümle)_

## Önerilen çözüm / gelecek çalışma
_(üye tarafından doldurulacak – test sonucuyla yöntem değiştirilemeyeceği için öneri olarak raporlanır)_
