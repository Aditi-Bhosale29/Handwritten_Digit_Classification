
import streamlit as st
import numpy as np
import cv2
from streamlit_drawable_canvas import st_canvas
from tensorflow.keras.models import load_model

# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="AI Digit Recognizer",
    page_icon="🔢",
    layout="wide",
    initial_sidebar_state="collapsed"
)

#========================================================
# Background
#========================================================
st.markdown("""
<style>
.stApp {
    background-color: #eef5ff;
}
</style>
""", unsafe_allow_html=True)
# =========================================================
# LOAD MODEL
# =========================================================

@st.cache_resource
def get_model(path="digit_recognition_model.keras"):
    return load_model(path)

model = get_model()


# =========================================================
# HEADER
# =========================================================

st.markdown("""
<h1 style="
    text-align: center;
    color: #1e3a8a;
    font-size: 42px;
    font-weight: 800;
    margin-bottom: 5px;
">
    ✍️ Handwritten Digit Recognition
</h1>

<p style="
    text-align: center;
    color: #64748b;
    font-size: 17px;
    margin-bottom: 30px;
">
    Draw a digit from 0 to 9 and let AI recognize your handwriting.
</p>
""", unsafe_allow_html=True)

# =========================================================
# MAIN APP LAYOUT
# =========================================================

left_col, right_col = st.columns([1, 1], gap="large")


# =========================================================
# DRAWING SECTION
# =========================================================

with left_col:

    st.markdown(
        '<div class="section-title">✍️ Draw Your Digit</div>',
        unsafe_allow_html=True
    )

    st.info("Draw one digit clearly inside the canvas.")

    canvas_result = st_canvas(
        fill_color="#000000",
        stroke_width=18,
        stroke_color="#FFFFFF",
        background_color="#000000",
        width=350,
        height=350,
        drawing_mode="freedraw",
        key="canvas"
    )

    st.write("")

    # predict_button = st.button(
    #     "🔮 Recognize Digit"
    # )
    st.markdown("""
    <style>
    div.stButton > button {
    background: linear-gradient(90deg, #2563eb, #7c3aed);
    color: white;
    border-radius: 10px;
    border: none;
    padding: 10px 25px;
    font-size: 18px;
    font-weight: bold;
    }

    div.stButton > button:hover {
    background: linear-gradient(90deg, #1d4ed8, #6d28d9);
    color: white;
    }
    </style>
    """, unsafe_allow_html=True)


    predict_button = st.button("🔮 Recognize Digit")


# =========================================================
# PREDICTION SECTION
# =========================================================

with right_col:

    st.markdown(
        '<div class="section-title">🤖 AI Prediction</div>',
        unsafe_allow_html=True
    )

    if predict_button:

        if canvas_result.image_data is None:

            st.warning("⚠️ Please draw a digit first.")

        else:

            # Convert canvas to uint8
            img = canvas_result.image_data.astype(np.uint8)

            # Convert RGBA to grayscale
            gray_img = cv2.cvtColor(
                img,
                cv2.COLOR_RGBA2GRAY
            )

            # Resize to 28x28
            gray_img = cv2.resize(
                gray_img,
                (28, 28)
            )

            # Normalize
            gray_img = gray_img / 255.0

            # Reshape
            input_img = gray_img.reshape(
                1,
                784
            )

            # Prediction
            result = model.predict(
                input_img,
                verbose=0
            )

            # Predicted digit
            predicted_digit = np.argmax(result)

            # Confidence
            confidence = np.max(result) * 100

            
            # =================================================
            # PROGRESS BAR
            # =================================================

            st.write("### 📊 Prediction Confidence")

            st.progress(
                int(confidence)
            )

            # =================================================
            # TOP 3 PREDICTIONS
            # =================================================

            st.write("### 🏆 Top Predictions")

            top_3 = np.argsort(
                result[0]
            )[::-1][:3]

            for rank, digit in enumerate(top_3):

                probability = result[0][digit] * 100

                st.write(
                    f"**{rank + 1}. Digit {digit}** — "
                    f"{probability:.2f}%"
                )

                st.progress(
                    int(probability)
               )
           

            # =================================================
            # PROCESSED IMAGE
            # =================================================

            st.write("### 🖼️ Processed Image")

            st.image(
                gray_img,
                width=150,
                caption="28 × 28 Model Input"
            )
            



# =========================================================
# FOOTER
# =========================================================

st.markdown("""
<div style="
    text-align: center;
    color: #1e3a8a;
    font-size: 16px;
    font-weight: 600;
    margin-top: 30px;
">
    ✨Built with Python, TensorFlow & Streamlit <br>
    🤖AI-Powered Handwritten Digit Recognition
</div>
""", unsafe_allow_html=True)
