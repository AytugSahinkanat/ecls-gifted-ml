# ECLS-K:2011 – Gifted programına katılımın ML/DL ile tahmini ve adillik denetimi

Bu repo, ECLS-K:2011 (NCES) kamuya açık verisiyle üstün yetenekli (gifted) programına
katılımı erken yıl verisinden tahmin eden makine öğrenmesi ve derin öğrenme analizlerini içerir.
Bulgular bir Word raporuna dökülür; makale yazımı bu reponun kapsamı dışındadır.

## Araştırma soruları

1. Anaokulu–2. sınıf verisi, 5. sınıfta gifted programına katılımı ne kadar iyi tahmin ediyor?
   (Lojistik regresyon baseline'ı, ağaç tabanlı ML, boylamsal DL)
2. Bu modeller ırk, yoksulluk ve cinsiyet grupları arasında adil mi?
   (Grup bazında TPR/FPR, seçilme oranı, kalibrasyon)
3. Tahmini en çok hangi değişkenler belirliyor? (SHAP)

## Veri

- Kaynak: ECLS-K:2011 Kindergarten–Fifth Grade Public-Use File (NCES 2019-050)
- İndirme: https://nces.ed.gov/ecls/dataproducts.asp
- Ham veri ve türetilmiş veri repoya **eklenmez** (`veri/` git dışında). Betikler veriyi
  NCES'ten indirip yeniden üretir.

## Kurulum

```bash
python3 -m venv .venv
./.venv/bin/pip install -r requirements.txt
```

## Yapı

```
src/        analiz betikleri
docs/       değişken listeleri ve notlar
sonuclar/   tablolar ve grafikler (küçük çıktılar)
rapor/      Word raporu
veri/       ham ve işlenmiş veri (git dışında)
```
