
import streamlit as st
import numpy as np
import pandas as pd
import cv2
import joblib
import gdown
import os

from skimage.feature import graycomatrix, graycoprops

st.set_page_config(
    page_title="Diabetic Retinopathy Detection",
    page_icon="👁️",
    layout="centered"
)

st.title("Diabetic Retinopathy Detection")
st.write("Upload a retinal fundus image to predict its DR stage.")

MODEL_ID = "14yQa2AmzSN7aAE-jvS0HCWSbGUfmXYBV"
MODEL_PATH = "smote_random_forest_model.pkl"

@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        gdown.download(
            id=MODEL_ID,
            output=MODEL_PATH,
            quiet=False
        )

    model = joblib.load(MODEL_PATH)
    selected_features = joblib.load("selected_features.pkl")
    return model, selected_features

def extract_features(image):
    img = cv2.resize(image, (128, 128))

    features = []

    for channel in range(3):
        features.append(np.mean(img[:, :, channel]))
        features.append(np.std(img[:, :, channel]))

    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    gray = (gray / 16).astype(np.uint8)

    glcm = graycomatrix(
        gray,
        distances=[1],
        angles=[0],
        levels=16,
        symmetric=True,
        normed=True
    )

    features.append(graycoprops(glcm, "contrast")[0, 0])
    features.append(graycoprops(glcm, "correlation")[0, 0])
    features.append(graycoprops(glcm, "energy")[0, 0])
    features.append(graycoprops(glcm, "homogeneity")[0, 0])

    edges = cv2.Canny(gray, 50, 150)
    features.append(np.mean(edges > 0))

    columns = [
        "red_mean", "red_std",
        "green_mean", "green_std",
        "blue_mean", "blue_std",
        "contrast", "correlation",
        "energy", "homogeneity",
        "edge_density"
    ]

    return pd.DataFrame([features], columns=columns)

uploaded_file = st.file_uploader(
    "Choose a retinal image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    image = np.array(
        __import__("PIL").Image.open(uploaded_file).convert("RGB")
    )

    st.image(image, caption="Uploaded Retinal Image", use_container_width=True)

    if st.button("Predict"):
        with st.spinner("Analyzing image..."):
            model, selected_features = load_model()

            feature_input = extract_features(image)
            feature_input = feature_input[list(selected_features)]

            prediction = model.predict(feature_input)[0]

            classes = {
                0: "No DR",
                1: "Mild",
                2: "Moderate",
                3: "Severe",
                4: "Proliferative DR"
            }

            st.success("Predicted Stage: " + classes[int(prediction)])

st.warning(
    "Educational project only. This model is not a medical diagnosis "
    "and should not replace examination by an eye specialist."
)
