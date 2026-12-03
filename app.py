
import streamlit as st
import numpy as np
import pandas as pd
import cv2
import joblib
import gdown
import os

from PIL import Image
from skimage.feature import graycomatrix, graycoprops


# ---------------- PAGE CONFIGURATION ----------------

st.set_page_config(
    page_title="Diabetic Retinopathy Detection",
    page_icon="👁️",
    layout="centered"
)

st.title("Diabetic Retinopathy Detection")
st.write(
    "Upload a retinal fundus image to predict its "
    "Diabetic Retinopathy stage."
)


# ---------------- MODEL FILE ----------------

MODEL_ID = "14yQa2AmzSN7aAE-jvS0HCWSbGUfmXYBV"

MODEL_PATH = "smote_random_forest_model.pkl"
FEATURE_PATH = "selected_features.pkl"


# ---------------- LOAD MODEL ----------------

@st.cache_resource
def load_model():

    if not os.path.exists(MODEL_PATH) or os.path.getsize(MODEL_PATH) == 0:

        gdown.download(
            id=MODEL_ID,
            output=MODEL_PATH,
            quiet=False
        )

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError("Model file could not be downloaded.")

    model = joblib.load(MODEL_PATH)

    selected_features = joblib.load(FEATURE_PATH)

    return model, selected_features


# ---------------- FEATURE EXTRACTION ----------------

def extract_features(image):

    img = cv2.resize(image, (128, 128))

    features = []

    # Color features

    for channel in range(3):

        features.append(np.mean(img[:, :, channel]))

        features.append(np.std(img[:, :, channel]))

    # Convert RGB to grayscale

    gray = cv2.cvtColor(
        img,
        cv2.COLOR_RGB2GRAY
    )

    gray = (gray / 16).astype(np.uint8)

    # GLCM texture features

    glcm = graycomatrix(
        gray,
        distances=[1],
        angles=[0],
        levels=16,
        symmetric=True,
        normed=True
    )

    features.append(
        graycoprops(glcm, "contrast")[0, 0]
    )

    features.append(
        graycoprops(glcm, "correlation")[0, 0]
    )

    features.append(
        graycoprops(glcm, "energy")[0, 0]
    )

    features.append(
        graycoprops(glcm, "homogeneity")[0, 0]
    )

    # Edge density

    edges = cv2.Canny(gray, 50, 150)

    features.append(np.mean(edges > 0))

    # Feature names

    columns = [
        "red_mean",
        "red_std",
        "green_mean",
        "green_std",
        "blue_mean",
        "blue_std",
        "contrast",
        "correlation",
        "energy",
        "homogeneity",
        "edge_density"
    ]

    return pd.DataFrame(
        [features],
        columns=columns
    )


# ---------------- IMAGE UPLOAD ----------------

uploaded_file = st.file_uploader(
    "Choose a retinal image",
    type=["jpg", "jpeg", "png"]
)


# ---------------- PREDICTION ----------------

if uploaded_file is not None:

    image = np.array(
        Image.open(uploaded_file).convert("RGB")
    )

    st.image(
        image,
        caption="Uploaded Retinal Image",
        use_container_width=True
    )

    if st.button("Predict"):

        try:

            with st.spinner("Analyzing retinal image..."):

                model, selected_features = load_model()

                feature_input = extract_features(image)

                feature_input = feature_input[
                    list(selected_features)
                ]

                prediction = model.predict(
                    feature_input
                )[0]

                classes = {
                    0: "No DR",
                    1: "Mild",
                    2: "Moderate",
                    3: "Severe",
                    4: "Proliferative DR"
                }

                predicted_class = classes[int(prediction)]

                st.success(
                    "Predicted Stage: " + predicted_class
                )

        except Exception as e:

            st.error("Prediction Error: " + str(e))


# ---------------- DISCLAIMER ----------------

st.warning(
    "Educational project only. This model is not a "
    "medical diagnosis and should not replace examination "
    "by an eye specialist."
)
