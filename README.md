# 🛵 Teslimat Süresi Tahmin Projesi

Restoran sipariş verileriyle bir siparişin **kaç dakikada teslim edileceğini** tahmin eden uçtan uca bir makine öğrenmesi projesi: veri temizleme → keşifsel analiz → drift kontrolü → model eğitimi → **Streamlit** sunumu ve canlı tahmin uygulaması.

![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?logo=streamlit&logoColor=white)
![scikit--learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white)
![License](https://img.shields.io/badge/license-MIT-green)

---

## 📑 İçindekiler

- [Genel Bakış](#-genel-bakış)
- [Klasör Yapısı](#-klasör-yapısı)
- [Kurulum](#-kurulum)
- [Çalıştırma Sırası (Notebooklar)](#-çalıştırma-sırası-notebooklar)
- [Drift Analizi Özeti](#-drift-analizi-özeti)
- [Model Sonuçları](#-model-sonuçları)
- [Streamlit: Sunum + Canlı Uygulama](#-streamlit-sunum--canlı-uygulama)
- [Kullanılan Teknolojiler](#-kullanılan-teknolojiler)
- [Lisans](#-lisans)

---

## 🔎 Genel Bakış

Bu proje, kurye, hava durumu, trafik yoğunluğu, mesafe ve sipariş bilgilerini kullanarak bir yemek teslimatının süresini (dakika cinsinden) tahmin eder. Üç farklı model (**Random Forest**, **XGBoost**, **LightGBM**) eğitilip karşılaştırılır ve en iyi model interaktif bir Streamlit uygulamasında canlı tahmin için kullanılır.

## 📁 Klasör Yapısı

```
proje/
├── data/
│   ├── train.csv                       # Ham eğitim verisi
│   ├── test.csv                        # Ham test verisi
│   ├── train_temizlenmis.csv           # Temizlenmiş + feature engineering uygulanmış eğitim verisi
│   ├── test_temizlenmis.csv            # Temizlenmiş + feature engineering uygulanmış test verisi
│   ├── drift_analizi_sonuclari.csv     # Train/test drift testi sonuçları
│   └── submission.csv                  # Test seti için üretilen tahminler
├── models/
│   ├── random_forest_model.pkl
│   ├── xgboost_model.pkl
│   ├── lightgbm_model.pkl
│   ├── label_encoders.pkl
│   ├── feature_columns.pkl
│   ├── best_model_name.pkl / best_model_file.pkl
│   └── model_comparison.csv
├── app/
│   ├── Sunum.py                        # Streamlit SUNUM (slaytlar) — çalıştırılacak ana dosya
│   ├── pages/
│   │   └── 1_🛵_Tahmin_Uygulaması.py   # Canlı tahmin ekranı
│   └── requirements.txt
├── veri_temizleme.ipynb                # 1. Veri temizleme + feature engineering
├── eda.ipynb                           # 2. Keşifsel veri analizi
├── drift_analizi.ipynb                 # 3. Train/test değişken drift analizi
└── model.ipynb                         # 4. Model eğitimi ve karşılaştırma
```

## ⚙️ Kurulum

```bash
git clone <(https://github.com/sevvalok/Teslimat-suresi-tahminleme/tree/main)>
cd proje
python3 -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r app/requirements.txt
```

## 🧭 Çalıştırma Sırası (Notebooklar)

| # | Notebook | Açıklama |
|---|----------|----------|
| 1 | `veri_temizleme.ipynb` | Ham verileri temizler, eksik değerleri doldurur, tarih/saat özelliklerini ve mesafeyi hesaplar. |
| 2 | `eda.ipynb` | Temizlenmiş veri üzerinde görselleştirme ve analiz yapar. |
| 3 | `drift_analizi.ipynb` | Train/test setleri arasında değişken bazında **KS testi** (sayısal) ve **Chi-Square testi** (kategorik) ile dağılım kayması (drift) kontrolü yapar. |
| 4 | `model.ipynb` | Kategorik değişkenleri encode eder; **Random Forest**, **XGBoost**, **LightGBM** modellerini eğitip MAE / RMSE / R² ile karşılaştırır, en iyi modeli ve encoder'ları `models/` klasörüne kaydeder. |

## 🧪 Drift Analizi Özeti

29 ortak değişkenden **28 tanesinde** train/test dağılımları arasında anlamlı bir fark bulunamadı (p ≥ 0.05) — bu, veri setinin rastgele bölünmüş olduğunu ve model validasyon skorlarının test setinde de geçerli olacağını destekliyor.

Tek istisna **`Weather_conditions`** (p < 0.001), ancak train/test arasındaki oran farkı sadece ~%1-3 seviyesinde — büyük örneklem boyutunda istatistiksel olarak anlamlı çıkan ama pratikte önemsiz (practically insignificant) bir fark. Detaylar `drift_analizi.ipynb`'de.

## 📊 Model Sonuçları

Validasyon seti (%20) üzerinde:

| Model             | MAE (dk) | RMSE (dk) | R²     |
|-------------------|---------:|----------:|-------:|
| **Random Forest** | **3.17** |  **3.98** | **0.820** |
| XGBoost           |     3.18 |      3.99 | 0.819 |
| LightGBM          |     3.18 |      3.98 | 0.819 |

Üç model de birbirine çok yakın sonuçlar veriyor; Streamlit uygulamasında istenen model seçilip aynı girdi için üç modelin tahmini de karşılaştırılabiliyor.

**En önemli özellikler:** kurye puanı, hava koşulları, trafik yoğunluğu, aynı anda yapılan teslimat sayısı, mesafe, kurye yaşı, araç durumu.

## 🚀 Streamlit: Sunum + Canlı Uygulama

```bash
cd app
pip install -r requirements.txt
python3 -m streamlit run Sunum.py
```

İki sayfalı bir Streamlit uygulaması açılır (sol menüden geçiş yapılabilir):

1. **Sunum** (`Sunum.py`) — projeyi anlatan, canlı veriden üretilen grafiklerle 8 slaytlık bir sunum: *Kapak → Problem & Veri Seti → Veri Temizleme → EDA → Drift Analizi → Modelleme → Sonuç & Öneriler → Canlı Uygulamaya Geçiş.* Üstteki/alttaki "◀ Önceki / Sonraki ▶" butonları veya sol menüden slaytlar arasında gezinilebilir.
2. **🛵 Tahmin Uygulaması** (`pages/1_🛵_Tahmin_Uygulaması.py`) — kart tabanlı arayüzle sipariş bilgilerini girip 3 modelden biriyle (veya hepsiyle karşılaştırmalı) teslimat süresi tahmini alınabiliyor.

> **Not (mesafe):** Önceki sürümde "şehirlerarası mesafe" gibi deneysel bir özellik vardı; şehirlerarası yemek teslimatı senaryosu gerçekçi olmadığı için kaldırıldı. Yerine kullanıcının **bulunduğu yerden restorana olan mesafeyi doğrudan km cinsinden girdiği** basit bir alan kondu (Google Maps'ten bakılabilir).

## 🛠 Kullanılan Teknolojiler

- **Python** — pandas, numpy, scikit-learn, XGBoost, LightGBM, joblib
- **Streamlit** — sunum ve canlı tahmin arayüzü
- **matplotlib** — görselleştirme
- **scipy** — KS / Chi-Square drift testleri

## 📄 Lisans

Bu proje eğitim/portföy amaçlıdır. Kullanılan veri seti ilgili kaynağın lisans koşullarına tabidir.
