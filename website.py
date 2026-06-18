import streamlit as st
import cv2
import numpy as np
import joblib
from PIL import Image
from skimage.feature import graycomatrix, graycoprops
from scipy.stats import skew, kurtosis
from scipy.stats import entropy

# ==========================================================
# PAGE CONFIG
# ==========================================================
st.set_page_config(
    page_title="Sistem Klasifikasi Mutu Telur",
    page_icon="🥚",
    layout="wide"
)

# ==========================================================
# CUSTOM CSS
# ==========================================================
st.markdown("""
<style>
.stApp {
    background: linear-gradient(
        135deg,
        #e3f2fd 0%,
        #bbdefb 30%,
        #90caf9 60%,
        #e8f5e9 100%
    );
}

.main-title {
    text-align: center;
    font-size: 48px;
    font-weight: bold;
    color: #0D47A1;
}

.sub-title {
    text-align: center;
    font-size: 20px;
    color: #455A64;
    margin-bottom: 30px;
}

.upload-box {
    padding: 10px;
    border-radius: 20px;
    background: transparent;
    box-shadow: none;
}

.result-card {
    padding: 25px;
    border-radius: 20px;
    text-align: center;
    font-size: 28px;
    font-weight: bold;
    box-shadow: 0px 8px 20px rgba(0,0,0,0.1);
    margin-top: 20px;
}

.result-card:hover {
    transform: scale(1.02);
    transition: 0.3s;
}

.mutu1 {
    background: linear-gradient(135deg, #C8E6C9, #A5D6A7);
    color: #1B5E20;
}

.mutu2 {
    background: linear-gradient(135deg, #FFF3CD, #FFE082);
    color: #F57F17;
}

.mutu3 {
    background: linear-gradient(135deg, #FFCDD2, #EF9A9A);
    color: #B71C1C;
}

.sidebar .sidebar-content {
    background: #1565C0;
}

.footer {
    text-align: center;
    font-size: 14px;
    color: gray;
    margin-top: 50px;
}
</style>
""", unsafe_allow_html=True)

# ==========================================================
# LOAD MODEL
# ==========================================================
model = joblib.load("model_telur.pkl")
label_encoder = joblib.load("label_encoder.pkl")
scaler = joblib.load("scaler.pkl")

# ==========================================================
# HSV FEATURE (6)
# ==========================================================
def ekstraksi_hsv(img_bgr):
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)

    H = hsv[:,:,0]
    S = hsv[:,:,1]
    V = hsv[:,:,2]

    return [
        np.mean(H),   # HSV_Mean_H
        np.mean(S),   # HSV_Mean_S
        np.mean(V),   # HSV_Mean_V
        np.std(H),    # HSV_Std_H
        np.std(S),    # HSV_Std_S
        np.std(V)     # HSV_Std_V
    ]

# ==========================================================
# G1 FEATURE (5)
# ==========================================================
def ekstraksi_g1(img_bgr):
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    hist = cv2.calcHist([gray],[0],None,[256],[0,256])
    hist = hist.flatten()
    hist_norm = hist / hist.sum()

    return [
        np.mean(gray),              # G1_Mean
        np.var(gray),               # G1_Variance
        skew(gray.flatten()),       # G1_Skewness
        kurtosis(gray.flatten()),   # G1_Kurtosis
        entropy(hist_norm + 1e-10)  # G1_Entropy
    ]

# ==========================================================
# G2 FEATURE (6)
# ==========================================================
def ekstraksi_g2(img_bgr):
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    gray_sc = (gray // 4).astype(np.uint8)

    glcm = graycomatrix(
        gray_sc,
        distances=[1],
        angles=[0],
        levels=64,
        symmetric=True,
        normed=True
    )

    asm = graycoprops(glcm, 'ASM')[0,0]
    contrast = graycoprops(glcm, 'contrast')[0,0]
    correlation = graycoprops(glcm, 'correlation')[0,0]
    energy = graycoprops(glcm, 'energy')[0,0]
    idm = graycoprops(glcm, 'homogeneity')[0,0]

    glcm_entropy = -np.sum(glcm * np.log2(glcm + 1e-10))

    return [
        asm,            # G2_ASM
        contrast,       # G2_Contrast
        correlation,    # G2_Correlation
        energy,         # G2_Energy
        idm,            # G2_IDM
        glcm_entropy    # G2_Entropy
    ]

# ==========================================================
# PREDIKSI (17 FITUR)
# ==========================================================
def prediksi_telur(image):
    img = np.array(image)
    img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

    fitur_hsv = ekstraksi_hsv(img_bgr)
    fitur_g1 = ekstraksi_g1(img_bgr)
    fitur_g2 = ekstraksi_g2(img_bgr)

    fitur = fitur_hsv + fitur_g1 + fitur_g2
    fitur = np.array(fitur).reshape(1, -1)

    fitur_scaled = scaler.transform(fitur)

    pred = model.predict(fitur_scaled)
    hasil = label_encoder.inverse_transform(pred)

    return hasil[0]

# ==========================================================
# SIDEBAR
# ==========================================================
st.sidebar.title("📘 Informasi Sistem")
st.sidebar.markdown("""
### Metode:
✅ HSV Color Feature  
✅ GLCM Texture Feature  
✅ Machine Learning Classification  

### Output:
- Mutu 1  
- Mutu 2  
- Mutu 3
""")

# ==========================================================
# HEADER
# ==========================================================
st.markdown(
    '<div class="main-title">🥚 Sistem Klasifikasi Mutu Telur</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="sub-title">Deteksi kualitas telur berbasis fitur warna HSV dan tekstur GLCM</div>',
    unsafe_allow_html=True
)

# ==========================================================
# LAYOUT
# ==========================================================
col1, col2 = st.columns([1,1])

with col1:
    st.markdown('<div class="upload-box">', unsafe_allow_html=True)

    uploaded_file = st.file_uploader(
        "📤 Upload gambar telur",
        type=["jpg", "jpeg", "png"]
    )

    st.markdown('</div>', unsafe_allow_html=True)

with col2:
    if uploaded_file is not None:
        image = Image.open(uploaded_file)

        st.image(
            image,
            caption="Preview Gambar",
            use_container_width=True
        )

# ==========================================================
# BUTTON PREDIKSI
# ==========================================================
if uploaded_file is not None:
    if st.button("🔍 Prediksi Sekarang"):

        hasil = prediksi_telur(image)

        if hasil == "Mutu1":
            st.markdown(
                f'<div class="result-card mutu1">✅ {hasil}<br>Kualitas Sangat Baik</div>',
                unsafe_allow_html=True
            )

        elif hasil == "Mutu2":
            st.markdown(
                f'<div class="result-card mutu2">⚠️ {hasil}<br>Kualitas Sedang</div>',
                unsafe_allow_html=True
            )

        else:
            st.markdown(
                f'<div class="result-card mutu3">❌ {hasil}<br>Kualitas Rendah</div>',
                unsafe_allow_html=True
            )

# ==========================================================
# FOOTER
# ==========================================================
st.markdown(
    '<div class="footer">Developed for Research & Academic Purposes</div>',
    unsafe_allow_html=True
)