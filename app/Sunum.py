import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

st.set_page_config(
    page_title="Proje Sunumu — Teslimat Süresi Tahmini",
    page_icon="📊",
    layout="wide",
)

DATA_DIR = "../data"
MODEL_DIR = "../models"

RENKLER = ["#3D5A80", "#EE6C4D", "#2A9D8F", "#F4A261", "#98C1D9", "#293241"]

# ------------------------------------------------------------------
# Genel tema
# ------------------------------------------------------------------
st.markdown(
    """
    <style>
    .stApp { background-color: #F7F9FB; }
    .slide-header {
        background: linear-gradient(135deg, #3D5A80 0%, #293241 100%);
        padding: 1.6rem 2rem; border-radius: 16px; margin-bottom: 1.3rem;
    }
    .slide-header h1 { color: white; margin: 0; font-size: 1.7rem; }
    .slide-header p { color: #C9D6E3; margin: 0.25rem 0 0 0; font-size: 0.9rem; }
    .info-card {
        background: white; padding: 1.1rem 1.3rem; border-radius: 14px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.06); margin-bottom: 0.8rem;
    }
    .accent-card {
        background: linear-gradient(135deg, #2A9D8F 0%, #21867a 100%);
        color: white; padding: 1.3rem; border-radius: 14px; text-align: center;
    }
    .accent-card h2 { margin: 0; font-size: 1.8rem; }
    .accent-card p { margin: 0.2rem 0 0 0; opacity: 0.9; font-size: 0.85rem; }
    div[data-testid="stMetric"] {
        background-color: white; padding: 0.7rem; border-radius: 12px;
        box-shadow: 0 2px 6px rgba(0,0,0,0.06);
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def stil_uygula(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_facecolor("#F7F9FB")


@st.cache_data
def veriyi_yukle():
    ham = pd.read_csv(f"{DATA_DIR}/train.csv")
    temiz = pd.read_csv(f"{DATA_DIR}/train_temizlenmis.csv")
    karsilastirma = pd.read_csv(f"{MODEL_DIR}/model_comparison.csv", index_col=0)
    drift = pd.read_csv(f"{DATA_DIR}/drift_analizi_sonuclari.csv")
    return ham, temiz, karsilastirma, drift


@st.cache_resource
def en_iyi_modeli_yukle():
    best_model_file = joblib.load(f"{MODEL_DIR}/best_model_file.pkl")
    best_model_name = joblib.load(f"{MODEL_DIR}/best_model_name.pkl")
    feature_columns = joblib.load(f"{MODEL_DIR}/feature_columns.pkl")
    model = joblib.load(f"{MODEL_DIR}/{best_model_file}")
    return model, best_model_name, feature_columns


ham, temiz, karsilastirma, drift = veriyi_yukle()
best_model, best_model_name, feature_columns = en_iyi_modeli_yukle()

# ------------------------------------------------------------------
# Slayt tanımları
# ------------------------------------------------------------------
if "slayt" not in st.session_state:
    st.session_state.slayt = 0

SLAYT_BASLIKLARI = [
    "Kapak",
    "Problem & Veri Seti",
    "Veri Temizleme",
    "Keşifsel Analiz",
    "Drift Analizi",
    "Modelleme",
    "Sonuç & Öneriler",
    "Canlı Uygulama",
]


def slide_0():
    st.markdown(
        """
        <div class="slide-header">
            <h1>🛵 Teslimat Süresi Tahmin Projesi</h1>
            <p>Veri Analizi Kursu — Bitirme Projesi</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    col1, col2 = st.columns([1.4, 1])
    with col1:
        st.markdown(
            """
            <div class="info-card">
            <b>Amaç:</b> Bir yemek siparişinin restorandan müşteriye ulaşana kadar
            geçecek süreyi (dakika), sipariş anındaki bilgilerden (mesafe, trafik,
            hava durumu, kurye bilgisi vb.) tahmin eden bir makine öğrenmesi modeli
            geliştirmek.<br><br>
            <b>Kapsam:</b> Veri temizleme → keşifsel analiz → drift kontrolü →
            model eğitimi/karşılaştırma → Streamlit ile canlı tahmin arayüzü.
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            f"""
            <div class="accent-card">
                <p>Veri Seti Büyüklüğü</p>
                <h2>{ham.shape[0]:,} sipariş</h2>
                <p>{ham.shape[1]} ham değişken</p>
            </div>
            """,
            unsafe_allow_html=True,
        )


def slide_1():
    st.markdown(
        """
        <div class="slide-header">
            <h1>📦 Problem & Veri Seti</h1>
            <p>Elimizde ne var, ne tahmin etmeye çalışıyoruz?</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Satır Sayısı", f"{ham.shape[0]:,}")
    c2.metric("Ham Değişken", ham.shape[1])
    c3.metric("Şehir Tipi", ham["City"].nunique())
    c4.metric("Hedef Değişken", "Time_taken(min)")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Değişken grupları**")
        st.markdown(
            """
            <div class="info-card">
            • <b>Kurye bilgisi:</b> yaş, puan, araç tipi/durumu<br>
            • <b>Konum:</b> restoran ve teslimat noktası koordinatları<br>
            • <b>Bağlam:</b> hava durumu, trafik, festival, şehir tipi<br>
            • <b>Zaman:</b> sipariş tarihi, sipariş/alım saatleri<br>
            • <b>Hedef:</b> gerçekleşen teslimat süresi (dakika)
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col2:
        fig, ax = plt.subplots(figsize=(5, 3.3))
        sayim = ham["City"].astype(str).str.strip().value_counts()
        ax.bar(sayim.index, sayim.values, color=RENKLER[:len(sayim)])
        ax.set_title("Şehir Tipine Göre Sipariş Sayısı", fontsize=11)
        stil_uygula(ax)
        plt.xticks(rotation=15)
        st.pyplot(fig, use_container_width=True)


def slide_2():
    st.markdown(
        """
        <div class="slide-header">
            <h1>🧹 Veri Temizleme & Özellik Mühendisliği</h1>
            <p>Ham veriden modele uygun veriye</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col1, col2 = st.columns([1, 1.2])
    with col1:
        st.markdown(
            """
            <div class="info-card">
            <b>Yapılan işlemler:</b><br>
            • Baştaki/sondaki boşluklar ve <code>"NaN"</code> string'ler temizlendi<br>
            • Sayısal/kategorik eksik değerler medyan/mode ile dolduruldu<br>
            • <code>Order_Date</code>'den gün, ay, hafta sonu gibi özellikler türetildi<br>
            • Sipariş verilme–alım saati farkından <code>order_prepare_time</code> hesaplandı<br>
            • Koordinatlardan <code>geopy</code> ile restoran-teslimat <code>distance</code>'ı hesaplandı<br>
            • Gereksiz kimlik sütunları (<code>ID</code>, <code>Delivery_person_ID</code>) çıkarıldı
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col2:
        obj_cols = ham.select_dtypes(include="object").columns
        ham_kopya = ham.copy()
        for c in obj_cols:
            ham_kopya[c] = ham_kopya[c].astype(str).str.strip()
        ham_kopya = ham_kopya.replace(["NaN", "nan", "None", ""], np.nan)
        eksikler = ham_kopya.isnull().sum()
        eksikler = eksikler[eksikler > 0].sort_values(ascending=False)

        fig, ax = plt.subplots(figsize=(5.5, 3.5))
        ax.barh(eksikler.index[::-1], eksikler.values[::-1], color=RENKLER[0])
        ax.set_title("Temizlik Öncesi Eksik Değer Sayısı", fontsize=11)
        stil_uygula(ax)
        st.pyplot(fig, use_container_width=True)

        st.markdown(
            f"""
            <div class="accent-card">
                <p>Temizlik sonrası toplam eksik değer</p>
                <h2>0</h2>
            </div>
            """,
            unsafe_allow_html=True,
        )


def slide_3():
    st.markdown(
        """
        <div class="slide-header">
            <h1>🔍 Keşifsel Veri Analizi</h1>
            <p>Teslimat süresini neler etkiliyor?</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col1, col2 = st.columns(2)
    with col1:
        fig, ax = plt.subplots(figsize=(5.5, 3.6))
        ax.hist(temiz["Time_taken(min)"], bins=30, color=RENKLER[0], edgecolor="white")
        ax.set_title("Teslimat Süresi Dağılımı", fontsize=11)
        ax.set_xlabel("dakika")
        stil_uygula(ax)
        st.pyplot(fig, use_container_width=True)
        ort = temiz["Time_taken(min)"].mean()
        st.caption(f"Ortalama teslimat süresi: **{ort:.1f} dakika**")

    with col2:
        fig, ax = plt.subplots(figsize=(5.5, 3.6))
        grup = temiz.groupby("Road_traffic_density")["Time_taken(min)"].mean().sort_values()
        ax.barh(grup.index, grup.values, color=RENKLER[:len(grup)])
        ax.set_title("Trafik Yoğunluğuna Göre Ortalama Süre", fontsize=11)
        ax.set_xlabel("dakika")
        stil_uygula(ax)
        st.pyplot(fig, use_container_width=True)

    col3, col4 = st.columns(2)
    with col3:
        fig, ax = plt.subplots(figsize=(5.5, 3.4))
        grup = temiz.groupby("multiple_deliveries")["Time_taken(min)"].mean()
        ax.bar(grup.index.astype(str), grup.values, color=RENKLER[2])
        ax.set_title("Çoklu Teslimat Sayısına Göre Ortalama Süre", fontsize=11)
        ax.set_ylabel("dakika")
        stil_uygula(ax)
        st.pyplot(fig, use_container_width=True)
    with col4:
        fig, ax = plt.subplots(figsize=(5.5, 3.4))
        grup = temiz.groupby("Festival")["Time_taken(min)"].mean()
        ax.bar(grup.index.astype(str), grup.values, color=[RENKLER[1], RENKLER[3]])
        ax.set_title("Festival Döneminde Ortalama Süre", fontsize=11)
        ax.set_ylabel("dakika")
        stil_uygula(ax)
        st.pyplot(fig, use_container_width=True)

    st.markdown(
        """
        <div class="info-card">
        Trafik yoğunluğu ve aynı anda yapılan teslimat sayısı arttıkça süre belirgin şekilde
        uzuyor; festival dönemlerinde de ortalama süre daha yüksek. Bu değişkenler model için
        güçlü sinyaller taşıyor.
        </div>
        """,
        unsafe_allow_html=True,
    )


def slide_4():
    st.markdown(
        """
        <div class="slide-header">
            <h1>🧪 Drift Analizi</h1>
            <p>Train ve test verisi aynı dağılımdan mı geliyor?</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    driftli_sayi = int(drift["drift_var_mi"].sum())
    toplam = len(drift)

    col1, col2 = st.columns([1.3, 1])
    with col1:
        drift_sirali = drift.sort_values("p_degeri")
        renk = [RENKLER[1] if d else RENKLER[2] for d in drift_sirali["drift_var_mi"]]
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.barh(drift_sirali["degisken"], -np.log10(drift_sirali["p_degeri"].clip(lower=1e-300)), color=renk)
        ax.axvline(-np.log10(0.05), color="#293241", linestyle="--", linewidth=1)
        ax.set_title("Değişken Bazında Drift Anlamlılığı (-log10 p-değeri)", fontsize=11)
        ax.set_xlabel("-log10(p) — çizgiden sağı: p < 0.05")
        stil_uygula(ax)
        st.pyplot(fig, use_container_width=True)
    with col2:
        st.markdown(
            f"""
            <div class="accent-card">
                <p>Drift bulunan değişken</p>
                <h2>{driftli_sayi} / {toplam}</h2>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.write("")
        st.markdown(
            """
            <div class="info-card">
            KS testi (sayısal) ve Chi-Square testi (kategorik) ile train/test dağılımları
            karşılaştırıldı. Neredeyse tüm değişkenlerde anlamlı bir fark bulunmadı — veri
            rastgele bölünmüş görünüyor.<br><br>
            Tek istisna olan <code>Weather_conditions</code>'ta bile oran farkı yalnızca
            ~%1-3 — istatistiksel olarak anlamlı ama pratikte küçük bir fark.
            </div>
            """,
            unsafe_allow_html=True,
        )


def slide_5():
    st.markdown(
        """
        <div class="slide-header">
            <h1>🤖 Modelleme</h1>
            <p>Üç model, tek karşılaştırma</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col1, col2 = st.columns(2)
    with col1:
        fig, ax = plt.subplots(figsize=(5.5, 3.8))
        ax.bar(karsilastirma.index, karsilastirma["MAE"], color=RENKLER[:len(karsilastirma)])
        ax.set_title("Ortalama Mutlak Hata — MAE (düşük iyi)", fontsize=11)
        ax.set_ylabel("dakika")
        stil_uygula(ax)
        st.pyplot(fig, use_container_width=True)
    with col2:
        fig, ax = plt.subplots(figsize=(5.5, 3.8))
        ax.bar(karsilastirma.index, karsilastirma["R2"], color=RENKLER[:len(karsilastirma)])
        ax.set_title("R² Skoru (yüksek iyi)", fontsize=11)
        ax.set_ylim(0, 1)
        stil_uygula(ax)
        st.pyplot(fig, use_container_width=True)

    col3, col4 = st.columns([1.4, 1])
    with col3:
        fi = pd.Series(best_model.feature_importances_, index=feature_columns).sort_values(ascending=False).head(10)
        fig, ax = plt.subplots(figsize=(6.5, 4))
        ax.barh(fi.index[::-1], fi.values[::-1], color=RENKLER[0])
        ax.set_title(f"{best_model_name} — En Önemli 10 Özellik", fontsize=11)
        stil_uygula(ax)
        st.pyplot(fig, use_container_width=True)
    with col4:
        en_iyi_satir = karsilastirma.loc[best_model_name]
        st.markdown(
            f"""
            <div class="accent-card">
                <p>En iyi model</p>
                <h2>{best_model_name}</h2>
                <p>MAE: {en_iyi_satir['MAE']:.2f} dk · R²: {en_iyi_satir['R2']:.3f}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.write("")
        st.markdown(
            """
            <div class="info-card">
            Üç modelin performansı birbirine oldukça yakın — bu, modelin sınırının
            algoritma seçiminden çok elimizdeki özelliklerden kaynaklandığını gösteriyor.
            </div>
            """,
            unsafe_allow_html=True,
        )


def slide_6():
    st.markdown(
        """
        <div class="slide-header">
            <h1>✅ Sonuç & Öneriler</h1>
            <p>Neyi başardık, neyi geliştirebiliriz?</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col1, col2 = st.columns(2)
    with col1:
        st.markdown(
            f"""
            <div class="info-card">
            <b>Sonuç:</b><br>
            • En iyi model <b>{best_model_name}</b>, ortalama <b>~3 dakika</b> hata ile
            teslimat süresini tahmin edebiliyor (R² ≈ 0.82)<br>
            • Trafik, çoklu teslimat sayısı ve hava durumu en belirleyici faktörler<br>
            • Train/test arasında ciddi bir veri kayması (drift) bulunmadı<br>
            • Model, Streamlit üzerinden interaktif bir arayüzle sunuluyor
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            """
            <div class="info-card">
            <b>Sınırlar & geliştirme fikirleri:</b><br>
            • Veri seti Hindistan'daki şehir-içi teslimatlara ait; farklı bir ülke/şehir
            için model yeniden eğitilmeli<br>
            • Hiperparametre optimizasyonu (GridSearch/Optuna) ile skorlar biraz daha
            iyileştirilebilir<br>
            • Gerçek yol mesafesi (routing API) kuş uçuşu mesafeden daha isabetli olabilir<br>
            • Canlı veri geldikçe periyodik drift kontrolü yapılmalı
            </div>
            """,
            unsafe_allow_html=True,
        )


def slide_7():
    st.markdown(
        """
        <div class="slide-header">
            <h1>🚀 Canlı Tahmin Uygulaması</h1>
            <p>Teoriden pratiğe geçelim</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        """
        <div class="info-card" style="text-align:center; padding:2.2rem;">
        <h3>Sunum burada bitiyor 🎉</h3>
        <p>Modeli canlı olarak denemek için soldaki menüden ya da aşağıdaki
        butondan <b>Tahmin Uygulaması</b> sayfasına geçebilirsin.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.write("")
    _, mid, _ = st.columns([1, 1.2, 1])
    with mid:
        st.page_link(
            "pages/1_🛵_Tahmin_Uygulaması.py",
            label="🛵 Tahmin Uygulamasını Aç",
            use_container_width=True,
        )


SLAYTLAR = [slide_0, slide_1, slide_2, slide_3, slide_4, slide_5, slide_6, slide_7]

# ------------------------------------------------------------------
# Navigasyon
# ------------------------------------------------------------------
with st.sidebar:
    st.header("📑 Slaytlar")
    for i, baslik in enumerate(SLAYT_BASLIKLARI):
        tip = "primary" if i == st.session_state.slayt else "secondary"
        if st.button(f"{i+1}. {baslik}", key=f"nav_{i}", use_container_width=True, type=tip):
            st.session_state.slayt = i

SLAYTLAR[st.session_state.slayt]()

st.write("")
nav1, nav2, nav3 = st.columns([1, 3, 1])
with nav1:
    if st.session_state.slayt > 0:
        if st.button("◀ Önceki", use_container_width=True):
            st.session_state.slayt -= 1
            st.rerun()
with nav2:
    st.markdown(
        f"<p style='text-align:center; color:#6b7a8f;'>Slayt {st.session_state.slayt + 1} / {len(SLAYTLAR)}</p>",
        unsafe_allow_html=True,
    )
with nav3:
    if st.session_state.slayt < len(SLAYTLAR) - 1:
        if st.button("Sonraki ▶", use_container_width=True):
            st.session_state.slayt += 1
            st.rerun()
