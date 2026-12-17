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
_(üye tarafından doldurulacak – her soru için 2–4 cümle)_

## Önerilen çözüm / gelecek çalışma
_(üye tarafından doldurulacak – test sonucuyla yöntem değiştirilemeyeceği için öneri olarak raporlanır)_
