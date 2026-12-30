# RetinaSight AI V2

## Intelligent Diabetic Retinopathy Classification

RetinaSight AI is an experimental AI-based application
for classifying diabetic retinopathy from retinal fundus
images.

## Features

- Retinal image upload
- Image preprocessing
- ResNet50 feature extraction
- 2048-dimensional feature representation
- Logistic Regression classification
- Five DR classification categories
- Interactive Streamlit interface

## Classification Categories

| Class | Description |
|---|---|
| DR0 | No DR |
| DR1 | Mild |
| DR2 | Moderate |
| DR3 | Severe |
| DR4 | Proliferative |

## Model Architecture

Retinal Fundus Image
        |
        v
Image Preprocessing
        |
        v
ResNet50 Feature Extraction
        |
        v
2048-Dimensional Features
        |
        v
StandardScaler
        |
        v
Logistic Regression
        |
        v
DR Classification

## Installation

Create environment:

python -m venv venv

Activate environment:

Windows:
venv\Scripts\activate

Install dependencies:

pip install -r requirements.txt

Run application:

streamlit run app.py

## Model File

Place the compatible model at:

final_model.joblib

## Evaluation

The model must be evaluated independently on a
patient-independent test dataset before reporting
performance on FDR26.

Do not transfer performance metrics from another
dataset to this project.

## Model Provenance

The classifier artifact is based on an externally
provided pretrained model. Its original source,
training dataset, and applicable redistribution
license must be documented and verified.

Feature extraction must match the model's original
training pipeline exactly.

## Disclaimer

This application is intended for educational and
research purposes only.

It is not a medical device and must not be used
for clinical diagnosis or treatment decisions.
