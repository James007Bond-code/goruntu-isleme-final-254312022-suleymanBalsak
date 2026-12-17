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
_(üye tarafından doldurulacak – her soru için 2–4 cümle)_

## Önerilen çözüm / gelecek çalışma
_(üye tarafından doldurulacak – test sonucuyla yöntem değiştirilemeyeceği için öneri olarak raporlanır)_
