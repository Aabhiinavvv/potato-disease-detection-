import streamlit as st
import numpy as np
import tensorflow as tf
from PIL import Image
import cv2
import pandas as pd


st.set_page_config(page_title="🌱 Plant Doctor AI", layout="wide")

MODEL_PATH = r"C:\Users\aabhi\Desktop\potatodisease\saved_models\plant_disease\1"

CLASS_NAMES = ["Early Blight", "Late Blight", "Healthy"]

# LOAD MODEL
@st.cache_resource()
def load_model():
    model = tf.keras.layers.TFSMLayer(
        MODEL_PATH,
        call_endpoint="serving_default"
    )
    return model

model = load_model()

# -----------------------------
# IMAGE PROCESSING
# -----------------------------
def preprocess_image(image):
    image = image.resize((256, 256))
    img_array = np.array(image) / 255.0
    return np.expand_dims(img_array, 0).astype(np.float32)

# -----------------------------
# PREDICTION FUNCTION
# -----------------------------
def predict(image):
    img = preprocess_image(image)
    prediction = model(img)
    prediction = list(prediction.values())[0].numpy()[0]

    return prediction


# -----------------------------
# UI HEADER
# -----------------------------
st.title("🌱 Plant Disease Detection AI")
st.markdown("### Upload a leaf image or use camera for real-time detection")

# -----------------------------
# SIDEBAR
# -----------------------------
st.sidebar.title("⚙️ Options")
mode = st.sidebar.radio("Choose Mode", ["Upload Image", "Live Camera"])

# -----------------------------
# DISEASE INFO
# -----------------------------
disease_info = {
    "Early Blight": "🟤 Caused by fungus. Use fungicide & remove infected leaves.",
    "Late Blight": "⚠️ Serious disease. Use copper-based sprays immediately.",
    "Healthy": "✅ Your plant is healthy. Keep it up!"
}

# -----------------------------
# IMAGE UPLOAD MODE
# -----------------------------
if mode == "Upload Image":

    uploaded_file = st.file_uploader("Upload Leaf Image", type=["jpg", "png", "jpeg"])

    if uploaded_file:
        image = Image.open(uploaded_file)

        col1, col2 = st.columns(2)

        with col1:
            st.image(image, caption="Uploaded Image", use_column_width=True)

        with col2:
            if st.button("🔍 Analyze"):
                prediction = predict(image)

                predicted_class = CLASS_NAMES[np.argmax(prediction)]
                confidence = np.max(prediction)

                st.success(f"Prediction: {predicted_class}")
                st.info(f"Confidence: {confidence:.2f}")

                # Bar chart
                df = pd.DataFrame({
                    "Class": CLASS_NAMES,
                    "Confidence": prediction
                })

                st.bar_chart(df.set_index("Class"))

                # Disease Info
                st.markdown("### 🧠 Diagnosis")
                st.write(disease_info[predicted_class])


# -----------------------------
# LIVE CAMERA MODE
# -----------------------------
elif mode == "Live Camera":

    run = st.checkbox("Start Camera")

    FRAME_WINDOW = st.image([])

    cap = cv2.VideoCapture(0)

    while run:
        ret, frame = cap.read()

        if not ret:
            st.error("Camera not working")
            break

        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(frame)

        prediction = predict(image)

        predicted_class = CLASS_NAMES[np.argmax(prediction)]
        confidence = np.max(prediction)

        # Show prediction on frame
        cv2.putText(frame,
                    f"{predicted_class} ({confidence:.2f})",
                    (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 0),
                    2)

        FRAME_WINDOW.image(frame)

    cap.release()