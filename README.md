# RetinaSight AI V2

AI-Based Diabetic Retinopathy Classification
Using ResNet50 and Logistic Regression.

## Overview

RetinaSight AI V2 is an experimental research
application for classifying diabetic retinopathy
from retinal fundus images.

It uses a pretrained ResNet50 model to extract
2048-dimensional image features and a Logistic
Regression classifier to predict five DR classes.

## Model Architecture

Input Retinal Image
       |
       v
Image Preprocessing
       |
       v
ResNet50 Feature Extraction
       |
       v
2048-D Feature Vector
       |
       v
StandardScaler
       |
       v
Logistic Regression
       |
       v
Five-Class Prediction

## DR Classes

| Label | Class |
|---|---|
| DR0 | No DR |
| DR1 | Mild |
| DR2 | Moderate |
| DR3 | Severe |
| DR4 | Proliferative DR |

## Preprocessing

- Image resizing to 224x224
- CLAHE contrast enhancement
- RGB to LAB conversion
- ImageNet normalization
- ResNet50 feature extraction

## Project Structure

RetinaSight-AI-V2/
|
|-- app.py
|-- final_model.joblib
|-- feature_extractor.py
|-- requirements.txt
|-- README.md
|-- config.py
|-- .gitignore

## Installation

Create a virtual environment:

python -m venv venv

Activate on Windows:

venv\Scripts\activate

Install dependencies:

pip install -r requirements.txt

Run the application:

streamlit run app.py

## Model

The classifier is supplied as:

final_model.joblib

The model expects 2048-dimensional features
extracted using the corresponding ResNet50 pipeline.

## Dataset and Evaluation

The upstream classifier was developed using
the APTOS 2019 dataset.

Its published test accuracy and macro F1
must not be interpreted as RetinaSight AI V2
performance on FDR26.

Independent testing on a patient-independent
FDR26 test set is required.

## Disclaimer

This application is intended for educational
and research purposes only.

It is not a medical device and must not be
used to diagnose patients or make treatment
decisions.

## Source

Original research implementation:

https://github.com/tulip-dev-67/diabetic-retinopathy-classification
