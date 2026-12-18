# EEM3146 — Susurluk RES 2025 GÖP Tahmin ve Teklif Sistemi

Bu depo, Bandırma Onyedi Eylül Üniversitesi **EEM3146 Elektrik Piyasası** dersi ara sınav ödevi kapsamında hazırlanmıştır. 2025 yılı EPİAŞ saatlik verileri (8.760 saat: Rüzgar üretimi, PTF, SMF ve SDF) kullanılarak Gün Öncesi Piyasası (GÖP) için üretim tahmini ve dengesizlik simülasyonu gerçekleştirilmiştir.

## Dosya Yapısı
- `run_pipeline.py`: Ham EPİAŞ CSV verilerini birleştirir, Ridge / HistGradientBoosting / Ensemble modellerini eğitir, finansal simülasyonu yapar ve grafikleri üretir.
- `requirements.txt`: Gerekli Python paketleri.
- `*.csv`: EPİAŞ Şeffaflık Platformu'ndan indirilen 2025 yılı 3'er aylık ham veri parçaları (Üretim, PTF, PTF/SMF ve SDF).

## Özet Sonuçlar (Test Dönemi — 2.571 Saat)
| Model / Senaryo | Metrik / Sonuç |
| :--- | :---: |
| **Ridge Regresyon (MAE)** | 18,960 MWh |
| **HistGradientBoosting (MAE)** | 21,536 MWh |
| **Ensemble Modeli (MAE / RMSE)** | 19,970 / 22,883 MWh |
| **Baz 1: Persistence (lag-24) Net Gelir** | 102.278.925,14 TL |
| **Baz 2: Ham Tahmin Teklifi Net Gelir** | 100.319.202,26 TL |
| **Önerilen: Risk Ayarlı Teklif Net Gelir** | 98.745.571,26 TL |

## Kurulum ve Çalıştırma
```bash
pip install -r requirements.txt
python run_pipeline.py
```
Bu komut çalıştırıldığında `merged_susurluk_2025.csv`, `metrics_susurluk_2025.json`, `net_gelir_karsilastirma.png` ve `tahmin_teklif_ornek.png` dosyaları otomatik olarak oluşturulur.