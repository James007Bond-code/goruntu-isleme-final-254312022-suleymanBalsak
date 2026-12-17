# Aslıhan Semiz Varlı – Tek çekirdek sınıflandırması, kare oylaması ve iz örtüşmesinin (B4) yorumu

**Kod:** `src/grup/aslihan.py` · **Tablolar:** `results/grup/aslihan_*.csv` · **Şekil:** `figures/grup/aslihan_oylama.png`

Bu analiz kilitten sonra yapılmıştır (kilit commit'i `bc2895c`); yöntemi, ayarları ve kilitli tahminleri değiştirmez.

## Koddan çıkan bulgular
- Tek çekirdek (k = 1) test doğruluğu D07'de A 0.67, B 0.63; D11'de (tek öznitelik) A 0.80.
- Oylamaya katılan çekirdek sayısı arttıkça kare doğruluğu yükseliyor: A-D11 k = 5'te 0.96, k = 15'te 1.00.
- Hatalar dengesiz: D07'de sekans 01 çekirdekleri daha sık yanlış sınıflanıyor (A-01 0.56, A-02 0.77).
- B4: test izlerinin %66–100'ü geliştirmede de görülüyor; yeni izlerde başarı farklı – sonuçlar kısmen iyimser olabilir.

## Tartışma soruları
1. Tek çekirdek %60–80 doğrulukla sınıflanırken kare oylaması neden %100'e çıkıyor? Kaç çekirdek yeterli?
2. Hatalar dengeli mi? Hangi sekansın çekirdekleri diğerine daha çok benziyor?
3. Test izlerinin geliştirmede de görülmesi sonuçları ne kadar iyimser yapıyor olabilir? Nasıl önlenirdi?

## Gözlem ve yorum
_(üye tarafından doldurulacak – her soru için 2–4 cümle)_

## Önerilen çözüm / gelecek çalışma
_(üye tarafından doldurulacak – test sonucuyla yöntem değiştirilemeyeceği için öneri olarak raporlanır)_
