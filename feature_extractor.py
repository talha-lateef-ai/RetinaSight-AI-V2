import cv2
import numpy as np
import torch

from PIL import Image
from torchvision import models, transforms

from config import (
    IMAGE_SIZE,
    FEATURE_COUNT,
    IMAGENET_MEAN,
    IMAGENET_STD,
    CLAHE_CLIP_LIMIT,
    CLAHE_TILE_GRID_SIZE
)


class RetinaFeatureExtractor:

    def __init__(self):

        # Select CPU or GPU
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        # Load pretrained ResNet50
        weights = models.ResNet50_Weights.DEFAULT

        self.model = models.resnet50(weights=weights)

        # Remove final classification layer
        self.model.fc = torch.nn.Identity()

        self.model = self.model.to(self.device)
        self.model.eval()

        # ImageNet normalization
        self.normalize = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(
                mean=IMAGENET_MEAN,
                std=IMAGENET_STD
            )
        ])

        # CLAHE
        self.clahe = cv2.createCLAHE(
            clipLimit=CLAHE_CLIP_LIMIT,
            tileGridSize=CLAHE_TILE_GRID_SIZE
        )

    def preprocess_image(self, image):

        # Convert PIL image to RGB array
        image = image.convert("RGB")
        image = np.array(image)

        # Resize to 224x224
        image = cv2.resize(
            image,
            IMAGE_SIZE,
            interpolation=cv2.INTER_LINEAR
        )

        # Convert RGB to LAB
        lab_image = cv2.cvtColor(
            image,
            cv2.COLOR_RGB2LAB
        )

        # Apply CLAHE on L channel
        lab_image[:, :, 0] = self.clahe.apply(
            lab_image[:, :, 0]
        )

        # Convert LAB back to RGB
        image = cv2.cvtColor(
            lab_image,
            cv2.COLOR_LAB2RGB
        )

        # Normalize
        tensor = self.normalize(image)

        return tensor.unsqueeze(0)

    def extract_features(self, image):

        # Preprocess image
        tensor = self.preprocess_image(image)

        tensor = tensor.to(self.device)

        # Extract ResNet50 features
        with torch.inference_mode():

            features = self.model(tensor)

        features = features.cpu().numpy()

        # Validate feature dimensions
        if features.shape != (1, FEATURE_COUNT):

            raise ValueError(
                f"Expected (1, {FEATURE_COUNT}) features, "
                f"received {features.shape}"
            )

        return features
