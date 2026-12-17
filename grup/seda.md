# Seda Erten – A ve B'nin hata türleri (kaçırma, bölünme, birleşme, yanlış pozitif) ve son işlem kararı

**Kod:** `src/grup/seda.py` · **Tablolar:** `results/grup/seda_*.csv` · **Şekil:** `figures/grup/seda_hatalar.png`

Bu analiz kilitten sonra yapılmıştır (kilit commit'i `bc2895c`); yöntemi, ayarları ve kilitli tahminleri değiştirmez.

## Koddan çıkan bulgular
- A, GT çekirdeklerinin sekans 01'de %56'sını kaçırıyor (soluk çekirdekler Otsu eşiğinin altında kalıyor).
- A, sekans 02'de çekirdeklerin %66'sını bölüyor (çekirdekçik = koyu delik → watershed iki parçaya ayırıyor). B'de kaçırma yok.
- Son işlemde çekirdek kaybı: A-02'de TRA işaretlerinin %14'ü kayboluyor; B'de kayıp ≈ %0.
- Delik doldurma A'nın bölünmesini azaltırdı ama komşuları birleştiriyordu (doğrulama MAE 2.06 → 6.97), bu yüzden kapatıldı.

## Tartışma soruları
1. A'nın en sık hatası hangisi, hangi sekansta yoğunlaşıyor? Galerideki örneklerde ortak görsel özellik ne?
2. Son işlem (küçük nesne silme + watershed) gerçek çekirdek kaybettiriyor mu? Delik doldurma neden kapatıldı?
3. Sınır hatası şekil ve doku özniteliklerini ne kadar bozuyor; bu, sınıflandırmayı nasıl etkiler?

## Gözlem ve yorum
1. **A'nın en sık hatası iki türlü ve sekansa bağlı.** Sekans 01'de baskın hata kaçırma: GT çekirdeklerinin %56'sı. Hata galerisindeki kaçırılan çekirdeklerin ortak özelliği soluk olmaları; Otsu eşiği parlak çekirdeklere göre belirlendiği için arka plana yakın yoğunluktaki çekirdekler maskeye girmiyor. Sekans 02'de baskın hata bölünme (%66): bu çekirdeklerde koyu çekirdekçik var. Eşikleme çekirdekçiği delik olarak bırakıyor, uzaklık dönüşümünde birden çok tepe oluşuyor ve watershed çekirdeği ikiye bölüyor. B'de kaçırma hiç yok; bölünme yalnızca sekans 02'de görülüyor (%21).
2. **Son işlem gerçek çekirdek kaybettiriyor mu?** B'de neredeyse hiç (%0–0.2). A'da sekans 02'de TRA işaretlerinin %14'ü son işlemde kayboluyor: bölünen parçalar 150 piksel alan eşiğinin altına düşüp siliniyor. Delik doldurma çekirdekçik deliklerini kapatıp bölünmeyi azaltırdı. Ancak A'nın maskesinde komşu çekirdekler arasındaki kapalı boşlukları da doldurarak çekirdekleri birleştirdi; doğrulamada MAE 2.06'dan 6.97'ye çıktı. Bu yüzden iki yöntem için ortak ayar olarak kapatıldı.
3. **Sınır hatası.** GT ile eşleşen çekirdeklerde A'nın alan hatası %18–21, dairesellik hatası %25–40. B'de bu değerler %3–6. Doku ve parlaklık öznitelikleri sınır hatasından daha az etkileniyor (A'da ortalama yoğunluk %5–9, kontrast %4–7). Bu, şekil özniteliklerinin A'da güvenilmez olduğunu gösteriyor; nitekim şekil grubu sınıflandırmada en zayıf grup.

## Önerilen çözüm / gelecek çalışma
- Kaçırma için: global Otsu yerine yerel/uyarlamalı eşik ya da iki seviyeli eşik (parlak ve soluk çekirdek için). Bireysel vize çalışmasında uyarlamalı eşik doğrulamada daha düşük hata vermişti.
- Bölünme için: delik doldurmayı yalnızca tek bir bileşenin içindeki küçük deliklere uygulamak, yani alanı belirli bir eşikten küçük ve tamamen tek nesne tarafından çevrilen delikler. Böylece çekirdekçik kapanır, çekirdekler arası boşluk kapanmaz.
- Bu öneriler test sonucundan sonra ortaya çıktığı için yöntem değiştirilmedi; gelecek çalışmada doğrulama bloğunda denenmelidir.
