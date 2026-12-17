# Grup katkıları

Final ödevi ders hocasının izniyle dört kişilik grup çalışması olarak yapılmıştır. Ortak kod, segmentasyon,
öznitelik ve sınıflandırma hattı `src/` altındadır. Kilitten sonra her üye bir konunun sahibi olarak ek analiz
yürütmüş ve yorumlamıştır.

| Üye | Öğrenci no | Konu | Kod | Yazılı değerlendirme |
|---|---|---|---|---|
| Süleyman Balsak | 254312022 | Kod hattı, U-Net eğitimi, A–B segmentasyon karşılaştırması | `src/`, `src/grup/suleyman.py` | [suleyman.md](suleyman.md) |
| Seda Erten | 254312008 | Hata türleri, son işlem kararı, çekirdek kaybı | `src/grup/seda.py` | [seda.md](seda.md) |
| İlkin Urcan | 244329078 | Öznitelik ayırt ediciliği, tekrar eden bilgi, parlaklık bağımlılığı | `src/grup/ilkin.py` | [ilkin.md](ilkin.md) |
| Aslıhan Semiz Varlı | 254329024 | Sınıflandırma, kare oylaması, iz örtüşmesi (B4) | `src/grup/aslihan.py` | [aslihan.md](aslihan.md) |

**Görsel tahmin kontrolü:** dört üye doğrulama karelerini (G01–G10) birbirinden bağımsız ve sonuçları görmeden
tahmin eder; cevaplar `gorsel_cevaplar.csv` dosyasındadır.

> **Not (Süleyman Balsak):** İlk cevaplar 0/1 etiketleri ters eşlenerek yazıldı (soldaki örnek sınıf 0 iken
> "sağdakine benziyor" anlamında 0 yazıldı). Bu, cevaplar puanlanıp 10/10 ters çıktıktan sonra gözlemcinin
> kendisi tarafından doğrulandı. Ham cevaplar `suleyman_ham` sütununda korunmuştur; `suleyman` sütunu eşleme
> düzeltilmiş hâlidir. Kareler doğru iki gruba ayrılmıştır; raporda iki değer de verilir.

`src/grup/gorsel.py` bireysel doğruluğu, gözlemciler
arası uyumu (Fleiss κ), grup çoğunluğunu ve D12 ile karşılaştırmayı hesaplar.

Bütün grup analizleri: `python -m src.grup.calistir` (veya `main.ipynb` Bölüm 9).
