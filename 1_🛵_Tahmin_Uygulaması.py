import datetime
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Tahmin Uygulaması",
    page_icon="🛵",
    layout="wide",
)

MODEL_DIR = "../models"

st.markdown(
    """
    <style>
    .stApp { background-color: #F7F9FB; }
    .main-header {
        background: linear-gradient(135deg, #3D5A80 0%, #293241 100%);
        padding: 1.8rem 2rem; border-radius: 16px; margin-bottom: 1.5rem;
    }
    .main-header h1 { color: white; margin: 0; font-size: 1.9rem; }
    .main-header p { color: #C9D6E3; margin: 0.3rem 0 0 0; font-size: 0.95rem; }
    .result-card {
        background: linear-gradient(135deg, #2A9D8F 0%, #21867a 100%);
        padding: 1.6rem; border-radius: 16px; text-align: center; color: white;
        box-shadow: 0 4px 14px rgba(0,0,0,0.12);
    }
    .result-card h2 { margin: 0; font-size: 2.4rem; }
    .result-card p { margin: 0.2rem 0 0 0; opacity: 0.9; }
    div[data-testid="stMetric"] {
        background-color: white; padding: 0.8rem; border-radius: 12px;
        box-shadow: 0 2px 6px rgba(0,0,0,0.06);
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_artifacts():
    encoders = joblib.load(f"{MODEL_DIR}/label_encoders.pkl")
    feature_columns = joblib.load(f"{MODEL_DIR}/feature_columns.pkl")
    comparison = pd.read_csv(f"{MODEL_DIR}/model_comparison.csv", index_col=0)
    models = {
        "Random Forest": joblib.load(f"{MODEL_DIR}/random_forest_model.pkl"),
        "XGBoost": joblib.load(f"{MODEL_DIR}/xgboost_model.pkl"),
        "LightGBM": joblib.load(f"{MODEL_DIR}/lightgbm_model.pkl"),
    }
    best_model_name = joblib.load(f"{MODEL_DIR}/best_model_name.pkl")
    return models, encoders, feature_columns, best_model_name, comparison


models, encoders, feature_columns, best_model_name, comparison = load_artifacts()

st.markdown(
    """
    <div class="main-header">
        <h1>🛵 Teslimat Süresi Tahmin Uygulaması</h1>
        <p>Sipariş detaylarını girin, üç farklı makine öğrenmesi modeliyle teslimat süresi
        (dakika) tahmini alın.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("⚙️ Ayarlar")
    secili_model_adi = st.selectbox(
        "Kullanılacak Model", list(models.keys()),
        index=list(models.keys()).index(best_model_name),
    )
    st.caption(f"🏆 En iyi model (en düşük MAE): **{best_model_name}**")

    st.divider()
    st.subheader("📊 Model Performansları")
    st.dataframe(comparison.style.format("{:.3f}").highlight_min(subset=["MAE", "RMSE"], color="#d4f5ec"))
    st.caption("MAE/RMSE: düşük iyi · R²: 1'e yakın iyi")

model = models[secili_model_adi]

col_left, col_right = st.columns([1.3, 1])

with col_left:
    st.subheader("📋 Sipariş Bilgileri")

    c1, c2 = st.columns(2)
    with c1:
        age = st.slider("Kurye Yaşı", 18, 50, 30)
        ratings = st.slider("Kurye Puanı", 1.0, 5.0, 4.6, step=0.1)
        vehicle_condition = st.select_slider("Araç Durumu (0=Kötü, 3=Çok İyi)", options=[0, 1, 2, 3], value=2)
        vehicle_type = st.selectbox("Araç Tipi", list(encoders["Type_of_vehicle"].classes_))
        multiple_deliveries = st.select_slider("Aynı Anda Yapılan Teslimat", options=[0, 1, 2, 3], value=0)
    with c2:
        weather = st.selectbox("Hava Durumu", list(encoders["Weather_conditions"].classes_))
        traffic = st.selectbox("Trafik Yoğunluğu", list(encoders["Road_traffic_density"].classes_))
        order_type = st.selectbox("Sipariş Tipi", list(encoders["Type_of_order"].classes_))
        festival = st.selectbox("Festival Dönemi mi?", list(encoders["Festival"].classes_))
        city = st.selectbox("Şehir Tipi", list(encoders["City"].classes_))

    st.markdown("#### 📍 Mesafe")
    city_code = st.selectbox("Restoran Şehir Kodu (orijinal veri seti)", list(encoders["City_code"].classes_))
    distance_km = st.slider(
        "Bulunduğun yerden restorana uzaklık (km)", 0.5, 25.0, 5.0, step=0.1,
        help="Google Maps üzerinden restoran ile teslimat adresi arasındaki mesafeyi km cinsinden gir.",
    )
    st.caption("💡 İpucu: Kuş uçuşu mesafe yerine gerçek yol mesafesini kullanmak tahmini biraz daha isabetli kılar.")

    st.markdown("#### 🕒 Zamanlama")
    c3, c4, c5 = st.columns(3)
    with c3:
        order_date = st.date_input("Sipariş Tarihi", datetime.date.today())
    with c4:
        time_ordered = st.time_input("Sipariş Verilme Saati", datetime.time(19, 0))
    with c5:
        time_picked = st.time_input("Kurye Alım Saati", datetime.time(19, 10))

    hesapla = st.button("🚀 Teslimat Süresini Tahmin Et", type="primary", use_container_width=True)

with col_right:
    st.subheader("🎯 Tahmin Sonucu")

    if not hesapla:
        st.info("Soldaki formu doldurup **'Teslimat Süresini Tahmin Et'** butonuna basınca "
                "sonuç burada görünecek.")
    else:
        dt = pd.Timestamp(order_date)
        order_prepare_time = (
            datetime.datetime.combine(datetime.date.today(), time_picked)
            - datetime.datetime.combine(datetime.date.today(), time_ordered)
        ).total_seconds() / 60
        if order_prepare_time < 0:
            order_prepare_time += 1440

        row = {
            "Delivery_person_Age": age,
            "Delivery_person_Ratings": ratings,
            "Restaurant_latitude": 0.0,
            "Restaurant_longitude": 0.0,
            "Delivery_location_latitude": 0.0,
            "Delivery_location_longitude": 0.0,
            "Weather_conditions": weather,
            "Road_traffic_density": traffic,
            "Vehicle_condition": vehicle_condition,
            "Type_of_order": order_type,
            "Type_of_vehicle": vehicle_type,
            "multiple_deliveries": multiple_deliveries,
            "Festival": festival,
            "City": city,
            "City_code": city_code,
            "day": dt.day,
            "month": dt.month,
            "quarter": dt.quarter,
            "year": dt.year,
            "day_of_week": dt.dayofweek,
            "is_month_start": int(dt.is_month_start),
            "is_month_end": int(dt.is_month_end),
            "is_quarter_start": int(dt.is_quarter_start),
            "is_quarter_end": int(dt.is_quarter_end),
            "is_year_start": int(dt.is_year_start),
            "is_year_end": int(dt.is_year_end),
            "is_weekend": int(dt.dayofweek in [5, 6]),
            "order_prepare_time": order_prepare_time,
            "distance": distance_km,
        }

        input_df = pd.DataFrame([row])
        for col, le in encoders.items():
            val = str(input_df[col].iloc[0])
            if val not in le.classes_:
                val = le.classes_[0]
            input_df[col] = le.transform([val])
        input_df = input_df[feature_columns]

        tahmin = model.predict(input_df)[0]

        st.markdown(
            f"""
            <div class="result-card">
                <p>{secili_model_adi} tahmini</p>
                <h2>⏱️ {tahmin:.1f} dakika</h2>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.write("")
        m1, m2, m3 = st.columns(3)
        m1.metric("Mesafe", f"{distance_km:.1f} km")
        m2.metric("Hazırlık Süresi", f"{order_prepare_time:.0f} dk")
        m3.metric("Trafik", traffic)

        st.write("")
        st.markdown("**🔍 Diğer modeller aynı girdi için ne diyor?**")
        karsilastirma_satirlari = []
        for ad, mdl in models.items():
            p = mdl.predict(input_df)[0]
            karsilastirma_satirlari.append({"Model": ad, "Tahmin (dk)": round(p, 1)})
        st.dataframe(pd.DataFrame(karsilastirma_satirlari).set_index("Model"), use_container_width=True)

st.divider()
st.caption(
    "Bu uygulama, geçmiş teslimat verileriyle eğitilmiş makine öğrenmesi modellerine dayanır ve "
    "gerçek teslimat süresinden sapabilir."
)
