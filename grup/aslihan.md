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
1. **Tek çekirdekten kareye.** Tek bir çekirdek D07'de %62–67, D11'de A için %80 doğrulukla sınıflanıyor. Kare oylaması bağımsıza yakın çok sayıda zayıf kararı birleştirdiği için hata hızla azalıyor. A-D11'de 5 çekirdekle kare doğruluğu %96, 15 çekirdekle %100. Karelerde 20–33 çekirdek (kenar dışı) olduğu için D12'nin %100 olması şaşırtıcı değil. Ancak oylama, çekirdeklerin bağımsız olduğunu varsayıyor; aynı karedeki çekirdekler aynı parlaklık koşulunu paylaştığı için hatalar ilişkili olabilir. Doğruluğun 1'e bu kadar hızlı çıkması sekans düzeyinde güçlü bir ortak sinyal (parlaklık) olduğunu gösteriyor.
2. **Hata dengesi.** Hatalar dengesiz: D07'de sekans 01 çekirdeklerinin yalnızca %52–56'sı doğru, sekans 02'ninkilerin %72–77'si. Sekans 01'in soluk çekirdekleri sekans 02 çekirdeklerine benziyor ve 02 olarak etiketleniyor. D11'de (tek doku özniteliği) A için iki sekans dengeleniyor (%78 / %82).
3. **İz örtüşmesi (B4).** Aynı çekirdekler zaman blokları arasında yaşamaya devam ettiği için test izlerinin %66–100'ü geliştirmede de görülüyor (sekans 01'de neredeyse tamamı). Model kısmen aynı hücreleri tanıyor olabilir; bu, sonuçları iyimser yapar. A'da yeni izlerdeki başarı (%58, n = 19) ortak izlerden (%68) düşük; B'de tersine yeni izler daha iyi (%90, n = 80). Örnek sayısı az ve sonuç yönteme göre değişiyor. Kesin bir sızıntı etkisi gösterilemiyor, ancak risk raporlanmalı.

## Önerilen çözüm / gelecek çalışma
- Sızıntıyı önlemek için sekans içinde zaman bloğu yerine iz tabanlı bölme: aynı TRA izinin tüm gözlemleri aynı kümede kalır.
- Oylamada çekirdek kararlarının güvenine göre ağırlıklandırma (uzaklık farkı d0 − d1) ve karar yok eşiği; az çekirdekli karelerde daha temkinli karar.
- Daha genellenebilir bir değerlendirme için üçüncü bir bağımsız sekans ya da farklı mikroskop ayarıyla test.
