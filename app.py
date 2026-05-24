
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import base64
from io import BytesIO

# ---------------------------------------------------
# PAGE CONFIG
# ---------------------------------------------------
st.set_page_config(page_title="Arecanut YLD Detector", page_icon="🌿", layout="wide")

# ---------------------------------------------------
# WIDTH FIX
# ---------------------------------------------------
st.markdown("""
<style>
.block-container {
    max-width: 880px;
    margin-left: auto;
    margin-right: auto;
    padding-top: 1.6rem;
}
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------
# BASE CSS
# ---------------------------------------------------
st.markdown("""
<style>
html, body, [class*="css"] {
    font-family: "Inter", sans-serif;
}

[data-testid="stAppViewContainer"] {
    background: radial-gradient(circle at top left, #081021 0%, #020617 45%, #000000 100%);
}

.card {
    background: #020617;
    border-radius: 18px;
    padding: 22px;
    border: 1px solid #1f2937;
    box-shadow: 0px 0px 40px rgba(34,211,238,0.12);
    margin-bottom: 20px;
}

/* SMALL HEADER CARDS (ONLY THESE ARE SHRUNK) */
.small-card {
    padding: 10px 18px !important;
    height: 52px !important;
    display: flex;
    align-items: center;
    justify-content: flex-start;
}

.section-label {
    font-size: 11px;
    text-transform: uppercase;
    color: #9ca3af;
    font-weight: 600;
    letter-spacing: 0.10em;
}

.pred-main-label {
    font-size: 28px;
    font-weight: 900;
    text-align: center;
    text-shadow: 0 0 15px rgba(0,255,200,0.5);
}

.pred-center {
    text-align: center;
    width: 100%;
    margin-top: 10px;
}

.stage-badge {
    display: inline-block;
    padding: 9px 16px;
    border-radius: 999px;
    border: 1px solid #22d3ee;
    background: rgba(34,211,238,0.18);
    font-size: 13px;
    font-weight: 700;
    margin-top: 10px;
}

.risk-line {
    font-size: 15px;
    font-weight: 600;
    margin-top: 8px;
}

/* CSS PROGRESS BAR */
.progress-container {
    width: 100%;
    height: 15px;
    background: #0c1222;
    border-radius: 999px;
    border: 1px solid #1f2937;
    overflow: hidden;
    margin-top: 20px;
}

.progress-fill {
    height: 100%;
    width: 0%;
    border-radius: 999px;
    background: linear-gradient(90deg,#22d3ee,#3b82f6,#a855f7,#f97316,#ef4444);
    animation: fillAnim 1.3s ease-out forwards;
    box-shadow: 0 0 15px rgba(34,211,238,0.8);
}

@keyframes fillAnim {
    from { width: 0%; }
    to { width: VARWIDTH%; }
}

.leaf-img-container {
    overflow: hidden;
    border-radius: 14px;
}
.leaf-img-container img {
    transition: transform .35s ease-in-out;
}
.leaf-img-container img:hover {
    transform: scale(1.06);
}

.tips-box {
    background: rgba(255,255,255,0.03);
    padding: 12px 16px;
    border-radius: 14px;
    border: 1px solid #1f2937;
    margin-top: 10px;
    font-size: 14px;
    line-height: 1.55;
}

</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------
# FUNCTION TO ENCODE IMAGE
# ---------------------------------------------------
def encode_image(img):
    buffer = BytesIO()
    img.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode()

# ---------------------------------------------------
# LOAD MODEL
# ---------------------------------------------------
MODEL_PATH = r"C:\Users\DELL\Desktop\YLD  FINAL\models/yld_mobilenetv2.h5"

@st.cache_resource
def load_model(path):
    return tf.keras.models.load_model(path)

model = load_model(MODEL_PATH)

# ---------------------------------------------------
# LOGIC
# ---------------------------------------------------
def interpret(prob):
    if prob >= 0.5:
        return "non-diseased-leaf", prob, (1 - prob)
    else:
        return "disease-leaf", (1 - prob), (1 - prob)

def get_stage(d):
    if d < 0.20: return "Healthy"
    if d < 0.45: return "Initial Stage YLD"
    if d < 0.70: return "Moderate Stage YLD"
    return "Severe Stage YLD"

def stage_color(stage):
    return {
        "Healthy": "#00ff88",
        "Initial Stage YLD": "#ffe600",
        "Moderate Stage YLD": "#ff8c00",
        "Severe Stage YLD": "#ff3333",
    }.get(stage, "white")

def get_risk(d):
    if d < 0.30: return "Low risk", "🌱", "#00ff7f"
    elif d < 0.60: return "Moderate risk", "⚠️", "#ffcc00"
    else: return "High risk", "🚫", "#ff4444"

# ---------------------------------------------------
# UI
# ---------------------------------------------------

# HEADER
st.markdown("<div class='card'><h1 style='text-align:center;color:#22d3ee;'>🌿 Arecanut YLD Detector</h1></div>", unsafe_allow_html=True)

uploaded = st.file_uploader("Upload leaf image (JPG / PNG)", type=["jpg","jpeg","png"])

if uploaded:
    img = Image.open(uploaded).convert("RGB")
    col1, col2 = st.columns([1, 1])

    # ----------------------------------------------
    # LEFT: LEAF IMAGE
    # ----------------------------------------------
    with col1:
        st.markdown("<div class='card small-card'><span class='section-label'>Leaf Image</span></div>", unsafe_allow_html=True)

        base64_img = encode_image(img)

        st.markdown("<div class='leaf-img-container'>", unsafe_allow_html=True)
        st.markdown(
            f"""
            <img src="data:image/png;base64,{base64_img}" 
                style="
                    width:100%;
                    max-height:300px;
                    object-fit:cover;
                    border-radius:14px;
                ">
            """,
            unsafe_allow_html=True
        )
        st.markdown("</div>", unsafe_allow_html=True)

    # ----------------------------------------------
    # RIGHT: PREDICTION
    # ----------------------------------------------
    with col2:
        st.markdown("<div class='card small-card'><span class='section-label'>Prediction</span></div>", unsafe_allow_html=True)

        arr = np.expand_dims(np.array(img.resize((224,224))) / 255.0, axis=0)
        prob = float(model.predict(arr, verbose=0)[0][0])

        label, conf, dprob = interpret(prob)
        stage = get_stage(dprob)
        color = stage_color(stage)
        risk_text, risk_icon, risk_color = get_risk(dprob)

        # centered result
        st.markdown(f"""
        <div class='pred-center'>
            <div class='pred-main-label' style='color:{color}'>{label}</div>
            <div style='font-size:16px;color:#cbd5e1;margin-bottom:6px;'>
                Confidence: <b>{conf*100:.2f}%</b>
            </div>
            <div class='risk-line' style='color:{risk_color}'>{risk_icon} <b>{risk_text}</b></div>
            <span class='stage-badge'>Stage: <span style='color:{color}'>{stage}</span></span>
        </div>
        """, unsafe_allow_html=True)

        # --- PROGRESS BAR ---
        fill_width = int(dprob * 100)
        st.markdown(
            f"<style>@keyframes fillAnim {{ from {{width:0%;}} to {{width:{fill_width}%;}} }}</style>",
            unsafe_allow_html=True
        )

        st.markdown(f"""
        <div class="progress-container">
            <div class="progress-fill"></div>
        </div>
        <p style="color:#9ca3af;margin-top:6px;">{fill_width}% likelihood of disease</p>
        """, unsafe_allow_html=True)

    # ----------------------------------------------
    # STAGE-BASED GUIDANCE (REDUCED BOX)
    # ----------------------------------------------
    st.markdown("<div class='card small-card'><span class='section-label'>Stage-Based Guidance</span></div>", unsafe_allow_html=True)

    if stage == "Healthy":
        st.markdown("<div class='tips-box'>✔ Maintain irrigation & nutrients<br>✔ Weekly monitoring<br>✔ No corrective action needed</div>", unsafe_allow_html=True)

    elif stage == "Initial Stage YLD":
        st.markdown("<div class='tips-box'>✔ Improve drainage<br>✔ Apply mild Mg spray<br>✔ Track nearby palms</div>", unsafe_allow_html=True)

    elif stage == "Moderate Stage YLD":
        st.markdown("<div class='tips-box'>✔ Soil & tissue test<br>✔ Apply micronutrient mix<br>✔ Avoid pruning</div>", unsafe_allow_html=True)

    else:
        st.markdown("<div class='tips-box'>✔ Seek expert guidance<br>✔ Apply MgSO₄ + K₂O<br>✔ Check root health</div>", unsafe_allow_html=True)

else:
    st.info("Upload a leaf image to analyze.")
