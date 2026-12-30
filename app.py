import streamlit as st
import joblib
import pandas as pd

from PIL import Image

from config import MODEL_PATH, CLASS_NAMES
from feature_extractor import RetinaFeatureExtractor


st.set_page_config(
    page_title="RetinaSight AI",
    page_icon="👁️",
    layout="wide"
)


@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Model file not found: final_model.joblib"
        )

    return joblib.load(MODEL_PATH)


@st.cache_resource
def load_extractor():

    return RetinaFeatureExtractor()


def predict_image(image):

    model = load_model()

    extractor = load_extractor()

    features = extractor.extract_features(image)

    prediction = int(model.predict(features)[0])

    probabilities = model.predict_proba(features)[0]

    return prediction, probabilities


st.title("👁️ RetinaSight AI")

st.subheader(
    "Intelligent Diabetic Retinopathy Classification"
)

st.write(
    "Upload a retinal fundus image to obtain an "
    "experimental five-class classification result."
)

st.divider()


with st.sidebar:

    st.title("RetinaSight AI")

    st.write("Version 2.0")

    st.divider()

    st.write("Feature Extractor: ResNet50")

    st.write("Classifier: Logistic Regression")

    st.write("Feature Dimensions: 2048")

    st.divider()

    st.warning(
        "Research and educational use only. "
        "Not a medical diagnostic system."
    )


uploaded_file = st.file_uploader(
    "Upload Retinal Fundus Image",
    type=["jpg", "jpeg", "png"]
)


if uploaded_file:

    image = Image.open(uploaded_file).convert("RGB")

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Input Image")

        st.image(
            image,
            use_container_width=True
        )

    with col2:

        st.subheader("Classification")

        if st.button(
            "Analyze Image",
            type="primary",
            use_container_width=True
        ):

            try:

                with st.spinner("Analyzing retinal image..."):

                    prediction, probabilities = predict_image(image)

                st.success("Analysis completed")

                st.metric(
                    "Predicted DR Class",
                    CLASS_NAMES[prediction]
                )

                results = pd.DataFrame({
                    "Class": [
                        CLASS_NAMES[i] for i in range(5)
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

                st.subheader("Class Scores")

                st.dataframe(
                    results,
                    use_container_width=True,
                    hide_index=True
                )

                st.bar_chart(
                    results.set_index("Class")
                )

                st.warning(
                    "Model scores are not clinically calibrated "
                    "probabilities. Consult a qualified eye-care "
                    "professional for diagnosis."
                )

            except Exception as error:

                st.error(f"Prediction failed: {error}")


st.divider()

st.caption(
    "RetinaSight AI | Experimental Research Prototype"
)
