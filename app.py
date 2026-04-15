import streamlit as st
import numpy as np
import joblib
import os
import datetime

# Konfigurasi Halaman
st.set_page_config(page_title="AI Fuel Predictor", page_icon="⛽", layout="centered")

# ==========================================
# 1. LOAD MODEL & SCALER
# ==========================================
@st.cache_resource
def load_model():
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    MODEL_PATH = os.path.join(BASE_DIR, "model", "model_fuel.pkl")
    SCALER_PATH = os.path.join(BASE_DIR, "model", "scaler.pkl")
    
    try:
        model = joblib.load(MODEL_PATH)
        scaler = joblib.load(SCALER_PATH)
        return model, scaler, True
    except Exception as e:
        return None, None, False

model, scaler, is_ready = load_model()

# ==========================================
# 2. TAMPILAN UI STREAMLIT
# ==========================================
st.title("⛽ AI Fuel Predictor (Auto MPG)")
st.markdown("Prediksi efisiensi bahan bakar (Miles Per Gallon - MPG) dengan **11 Fitur Ekstraksi**.")

if not is_ready:
    st.error("❌ Model atau Scaler tidak ditemukan! Pastikan file di folder `model/` sudah benar.")
    st.stop()
else:
    st.success("✅ Model XGBoost (11 Features) Server Ready!")

st.markdown("---")
st.subheader("Masukkan Spesifikasi Kendaraan")

# Layout Input Dasar
col1, col2, col3 = st.columns(3)

with col1:
    cylinders = st.number_input("Cylinders", min_value=3, max_value=12, value=8, step=1)
    weight = st.number_input("Weight (lbs)", min_value=1500.0, max_value=5500.0, value=3504.0, step=10.0)

with col2:
    displacement = st.number_input("Displacement (cu.in)", min_value=50.0, max_value=500.0, value=307.0, step=1.0)
    acceleration = st.number_input("Acceleration (sec)", min_value=5.0, max_value=25.0, value=12.0, step=0.1)

with col3:
    horsepower = st.number_input("Horsepower", min_value=40.0, max_value=300.0, value=130.0, step=1.0)
    model_year = st.number_input("Model Year (e.g., 70)", min_value=70, max_value=82, value=70, step=1)

# Layout Input Kategori & Mesin
col4, col5 = st.columns(2)
with col4:
    origin_option = st.selectbox("Origin (Asal Produksi)", options=["USA", "Europe", "Japan"])
with col5:
    # Karena engine_size adalah fitur buatanmu, kita sediakan input khusus. 
    # (Biasanya ini dalam Liter, konversi dari displacement)
    default_engine = round(displacement / 61.0237, 1) # Konversi cu.in ke Liter
    engine_size = st.number_input("Engine Size (Liters)", min_value=0.5, max_value=8.0, value=float(default_engine), step=0.1)

st.markdown("---")

# ==========================================
# 3. LOGIKA PREDIKSI AI (FEATURE ENGINEERING)
# ==========================================
if st.button("🚀 Mulai Prediksi AI", use_container_width=True):
    try:
        # 1. Konversi Origin (One-Hot Encoding)
        origin_japan = 1 if origin_option == "Japan" else 0
        origin_usa = 1 if origin_option == "USA" else 0
        
        # 2. Perhitungan Fitur Otomatis (Feature Engineering)
        power_weight = horsepower / weight
        # Umur mobil = Tahun Sekarang - (1900 + Tahun Model)
        current_year = datetime.datetime.now().year
        vehicle_age = current_year - (1900 + model_year) 
        
        # 3. Menyusun Array persis seperti urutan model_fuel.pkl
        # Urutan: ['cylinders', 'displacement', 'horsepower', 'weight', 'acceleration', 
        #          'model_year', 'origin_japan', 'origin_usa', 'power_weight', 'engine_size', 'vehicle_age']
        features_array = np.array([[
            cylinders, 
            displacement, 
            horsepower, 
            weight, 
            acceleration, 
            model_year, 
            origin_japan, 
            origin_usa, 
            power_weight, 
            engine_size, 
            vehicle_age
        ]])
        
        # Tampilkan metrik fitur tambahan di layar agar terlihat canggih
        st.info(f"⚙️ **Auto-Calculated Features:** Power-to-Weight Ratio = `{power_weight:.4f}` | Vehicle Age = `{vehicle_age} Years`")
        
        # 4. Scaling & Prediksi
        features_scaled = scaler.transform(features_array)
        prediction = model.predict(features_scaled)[0]
        
        # 5. Tampilkan Hasil
        st.metric(label="Estimasi Konsumsi Bahan Bakar (MPG)", value=f"{prediction:.2f} MPG")
        st.balloons()

    except Exception as e:
        st.error(f"❌ Terjadi kesalahan prediksi: {e}")