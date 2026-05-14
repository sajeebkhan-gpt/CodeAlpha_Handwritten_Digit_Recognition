import streamlit as st
import numpy as np
import pandas as pd
import joblib
from PIL import Image, ImageOps
from sklearn.datasets import load_digits

# Load model and scaler
model = joblib.load("digit_recognition_model.pkl")
scaler = joblib.load("digit_scaler.pkl")

# Load sample dataset
digits = load_digits()

# Page configuration
st.set_page_config(
    page_title="Handwritten Digit Recognition",
    page_icon="🔢",
    layout="centered"
)

# Custom CSS
st.markdown("""
<style>
.header-box {
    background: linear-gradient(135deg, #4f46e5, #06b6d4);
    padding: 35px;
    border-radius: 22px;
    color: white;
    text-align: center;
    margin-bottom: 25px;
}

.header-box h1 {
    font-size: 42px;
    font-weight: 800;
    margin-bottom: 10px;
}

.header-box p {
    font-size: 17px;
    margin-bottom: 0;
}

.warning-box {
    background-color: #3f3f1f;
    padding: 15px 18px;
    border-radius: 14px;
    color: #fef3c7;
    border-left: 6px solid #facc15;
    margin-bottom: 22px;
    font-size: 15px;
}

.info-card {
    background-color: #111827;
    padding: 22px;
    border-radius: 18px;
    border: 1px solid #374151;
    margin-bottom: 22px;
}

.result-box {
    background-color: #064e3b;
    padding: 30px;
    border-radius: 22px;
    color: #d1fae5;
    border-left: 8px solid #10b981;
    margin-top: 22px;
    text-align: center;
}

.low-confidence-box {
    background-color: #78350f;
    padding: 22px;
    border-radius: 18px;
    color: #fde68a;
    border-left: 7px solid #f59e0b;
    margin-top: 20px;
}

.error-box {
    background-color: #7f1d1d;
    padding: 22px;
    border-radius: 18px;
    color: #fee2e2;
    border-left: 7px solid #ef4444;
    margin-top: 20px;
}

.footer {
    text-align: center;
    color: #9ca3af;
    margin-top: 40px;
    font-size: 14px;
}

.stButton > button {
    height: 50px;
    font-size: 17px;
    font-weight: 700;
    border-radius: 12px;
}
</style>
""", unsafe_allow_html=True)


def preprocess_uploaded_image(uploaded_image):
    """
    Detect digit area, crop it, center it, and resize to 8x8.
    """

    gray = uploaded_image.convert("L")
    gray = ImageOps.autocontrast(gray)

    img_array = np.array(gray)

    # Detect dark pixels
    threshold = 180
    digit_mask = img_array < threshold

    if digit_mask.sum() < 20:
        threshold = 220
        digit_mask = img_array < threshold

    if digit_mask.sum() < 20:
        return gray, None, None, None

    coords = np.argwhere(digit_mask)
    y_min, x_min = coords.min(axis=0)
    y_max, x_max = coords.max(axis=0)

    padding = 20
    height, width = img_array.shape

    x_min = max(x_min - padding, 0)
    y_min = max(y_min - padding, 0)
    x_max = min(x_max + padding, width)
    y_max = min(y_max + padding, height)

    cropped = gray.crop((x_min, y_min, x_max, y_max))
    cropped = ImageOps.autocontrast(cropped)

    inverted = ImageOps.invert(cropped)

    w, h = inverted.size
    max_side = max(w, h)

    square = Image.new("L", (max_side, max_side), color=0)

    paste_x = (max_side - w) // 2
    paste_y = (max_side - h) // 2

    square.paste(inverted, (paste_x, paste_y))

    resized = square.resize((8, 8), Image.Resampling.LANCZOS)

    processed_array = np.array(resized)
    processed_array = (processed_array / 255.0) * 16

    flattened = processed_array.reshape(1, -1)

    return gray, cropped, processed_array, flattened


def predict_digit(flattened_image):
    scaled_image = scaler.transform(flattened_image)

    prediction = model.predict(scaled_image)
    prediction_probability = model.predict_proba(scaled_image)

    predicted_digit = prediction[0]
    confidence = np.max(prediction_probability) * 100

    return predicted_digit, confidence, prediction_probability[0]


def show_prediction_result(predicted_digit, confidence, probabilities):
    st.markdown(f"""
    <div class="result-box">
        <h2>Predicted Digit: {predicted_digit}</h2>
        <h3>Prediction Confidence: {confidence:.2f}%</h3>
    </div>
    """, unsafe_allow_html=True)

    if confidence < 60:
        st.markdown("""
        <div class="low-confidence-box">
            <h3>Low Confidence Prediction</h3>
            <p>The model is not very sure about this prediction. Try a clearer, centered, and thicker handwritten digit image.</p>
        </div>
        """, unsafe_allow_html=True)

    probability_df = pd.DataFrame({
        "Digit": list(range(10)),
        "Probability": probabilities
    })

    st.markdown("### Prediction Probabilities")
    st.bar_chart(probability_df, x="Digit", y="Probability")


# Header
st.markdown("""
<div class="header-box">
    <h1>🔢 Handwritten Digit Recognition</h1>
    <p>Machine Learning based digit classification system</p>
</div>
""", unsafe_allow_html=True)

# Warning
st.markdown("""
<div class="warning-box">
    This app predicts handwritten digits from 0 to 9. Built-in sample digits work best because they match the training dataset.
    Uploaded real-world images may have lower accuracy due to lighting, shadows, and handwriting differences.
</div>
""", unsafe_allow_html=True)

# Mode selection
mode = st.radio(
    "Choose Prediction Mode",
    [
        "Test Built-in Sample Digit",
        "Upload Your Own Digit Image"
    ]
)

# Mode 1: Built-in sample digit
if mode == "Test Built-in Sample Digit":
    st.markdown("## Test Built-in Sample Digit")

    st.markdown("""
    <div class="info-card">
        Select a sample from the original dataset. This is useful for checking how well the trained model performs on known digit-style images.
    </div>
    """, unsafe_allow_html=True)

    sample_index = st.slider(
        "Select Sample Index",
        min_value=0,
        max_value=len(digits.images) - 1,
        value=0
    )

    sample_image = digits.images[sample_index]
    actual_digit = digits.target[sample_index]

    st.markdown("### Selected Sample")

    col1, col2 = st.columns(2)

    with col1:
        st.image(sample_image, caption=f"Actual Digit: {actual_digit}", width=220, clamp=True)

    with col2:
        st.metric("Actual Digit", actual_digit)
        st.metric("Sample Index", sample_index)

    flattened_image = sample_image.reshape(1, -1)

    if st.button("Predict Sample Digit", use_container_width=True):
        predicted_digit, confidence, probabilities = predict_digit(flattened_image)
        show_prediction_result(predicted_digit, confidence, probabilities)

# Mode 2: Upload image
else:
    st.markdown("## Upload Your Own Digit Image")

    st.markdown("""
    <div class="info-card">
        Upload a clear image of one handwritten digit. For best results, use a dark digit on a light background, centered and cropped closely.
    </div>
    """, unsafe_allow_html=True)

    uploaded_file = st.file_uploader(
        "Choose an image file",
        type=["png", "jpg", "jpeg"]
    )

    if uploaded_file is not None:
        uploaded_image = Image.open(uploaded_file)

        gray, cropped, processed_array, flattened_image = preprocess_uploaded_image(uploaded_image)

        st.markdown("### Original Image")
        st.image(uploaded_image, caption="Uploaded Image", use_container_width=True)

        if cropped is None:
            st.markdown("""
            <div class="error-box">
                <h3>Digit could not be detected clearly.</h3>
                <p>Please upload a clearer image with a dark digit on a light background.</p>
            </div>
            """, unsafe_allow_html=True)

        else:
            col1, col2 = st.columns(2)

            with col1:
                st.markdown("### Cropped Digit")
                st.image(cropped, caption="Detected and Cropped Digit", use_container_width=True)

            with col2:
                st.markdown("### Processed 8x8 Image")
                st.image(processed_array, caption="Final Image Used by Model", width=220, clamp=True)

            if st.button("Predict Uploaded Digit", use_container_width=True):
                predicted_digit, confidence, probabilities = predict_digit(flattened_image)
                show_prediction_result(predicted_digit, confidence, probabilities)

    else:
        st.info("Please upload a digit image to start prediction.")

# Footer
st.markdown("""
<div class="footer">
    Developed by Sajeeb Khan | CodeAlpha Machine Learning Internship
</div>
""", unsafe_allow_html=True)