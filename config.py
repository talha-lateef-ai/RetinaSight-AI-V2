from pathlib import Path

# Project directory
BASE_DIR = Path(__file__).resolve().parent

# Model file
MODEL_PATH = BASE_DIR / "final_model.joblib"

# Image settings
IMAGE_SIZE = (224, 224)
FEATURE_COUNT = 2048

# Original repository class order
CLASS_NAMES = {
    0: "No DR",
    1: "Mild DR",
    2: "Moderate DR",
    3: "Severe DR",
    4: "Proliferative DR"
}

# RetinaSight display labels
DR_LABELS = {
    0: "DR0 - No Diabetic Retinopathy",
    1: "DR1 - Mild",
    2: "DR2 - Moderate",
    3: "DR3 - Severe",
    4: "DR4 - Proliferative"
}

# ImageNet normalization
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# CLAHE settings
CLAHE_CLIP_LIMIT = 2.0
CLAHE_TILE_GRID_SIZE = (8, 8)
