import streamlit as st
import joblib
import numpy as np
import pandas as pd

from PIL import Image

from config import MODEL_PATH, DR_LABELS
from feature_extractor import RetinaFeatureExtractor


# -----------------------------------
# PAGE CONFIGURATION
# -----------------------------------

st.set_page_config(
    page_title="RetinaSight AI V2",
    page_icon="👁️",
    layout="wide"
)


# -----------------------------------
# LOAD MODEL
# -----------------------------------

@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():

        raise FileNotFoundError(
            "final_model.joblib not found!"
        )

    return joblib.load(MODEL_PATH)


# -----------------------------------
# LOAD FEATURE EXTRACTOR
# -----------------------------------

@st.cache_resource
def load_extractor():

    return RetinaFeatureExtractor()


# -----------------------------------
# PREDICTION FUNCTION
# -----------------------------------

def predict_retinopathy(image):

    model = load_model()

    extractor = load_extractor()

    # Extract 2048 features
    features = extractor.extract_features(image)

    # Predict class
    prediction = int(model.predict(features)[0])

    # Predict probabilities
    probabilities = model.predict_proba(features)[0]

    return prediction, probabilities


# -----------------------------------
# HEADER
# -----------------------------------

st.title("👁️ RetinaSight AI V2")

st.markdown(
    """
    ### AI-Based Diabetic Retinopathy Classification

    Upload a retinal fundus image to obtain an experimental
    five-class classification result.
    """
)

st.divider()


# -----------------------------------
# SIDEBAR
# -----------------------------------

with st.sidebar:

    st.title("RetinaSight AI")

    st.write("Version 2.0")

    st.markdown("---")

    st.subheader("Model Information")

    st.write("Feature Extractor: ResNet50")

    st.write("Classifier: Logistic Regression")

    st.write("Feature Dimensions: 2048")

    st.markdown("---")

    st.warning(
        "Research and educational use only. "
        "Not a medical diagnostic system."
    )


# -----------------------------------
# IMAGE UPLOAD
# -----------------------------------

uploaded_file = st.file_uploader(
    "Upload Retinal Fundus Image",
    type=["jpg", "jpeg", "png"]
)


if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Uploaded Image")

        st.image(
            image,
            use_container_width=True
        )

    with col2:

        st.subheader("Analysis")

        st.write(
            "Click below to analyze the retinal image."
        )

        if st.button(
            "Analyze Retina",
            type="primary",
            use_container_width=True
        ):

            try:

                with st.spinner(
                    "Extracting features and analyzing image..."
                ):

                    prediction, probabilities = (
                        predict_retinopathy(image)
                    )

                # -----------------------------------
                # RESULT
                # -----------------------------------

                st.success("Analysis completed!")

                predicted_label = DR_LABELS[prediction]

                st.subheader("Prediction Result")

                st.metric(
                    "Predicted DR Class",
                    predicted_label
                )

                # -----------------------------------
                # PROBABILITY SCORES
                # -----------------------------------

                st.subheader("Class Scores")

                results = pd.DataFrame({

                    "DR Class": [
                        DR_LABELS[i]
                        for i in range(5)
                    ],

                    "Model Score (%)": [
                        round(float(p) * 100, 2)
                        for p in probabilities
                    ]

                })

                results = results.sort_values(
                    "Model Score (%)",
                    ascending=False
                )

                st.dataframe(
                    results,
                    use_container_width=True,
                    hide_index=True
                )

                chart_data = results.set_index(
                    "DR Class"
                )

                st.bar_chart(
                    chart_data["Model Score (%)"]
                )

                st.warning(
                    "These are model-generated scores, "
                    "not clinically calibrated probabilities. "
                    "Consult an eye-care professional for diagnosis."
                )

            except Exception as error:

                st.error(
                    f"Prediction failed: {error}"
                )


# -----------------------------------
# FOOTER
# -----------------------------------

st.divider()

st.caption(
    "RetinaSight AI V2 | Educational and Research Prototype"
)
