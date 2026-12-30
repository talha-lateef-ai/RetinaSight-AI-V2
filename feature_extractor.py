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

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        weights = models.ResNet50_Weights.DEFAULT

        self.model = models.resnet50(weights=weights)

        self.model.fc = torch.nn.Identity()

        self.model = self.model.to(self.device)

        self.model.eval()

        self.normalize = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(
                mean=IMAGENET_MEAN,
                std=IMAGENET_STD
            )
        ])

        self.clahe = cv2.createCLAHE(
            clipLimit=CLAHE_CLIP_LIMIT,
            tileGridSize=CLAHE_TILE_GRID_SIZE
        )

    def preprocess_image(self, image):

        image = image.convert("RGB")

        image = np.array(image)

        image = cv2.resize(
            image,
            IMAGE_SIZE,
            interpolation=cv2.INTER_LINEAR
        )

        lab = cv2.cvtColor(
            image,
            cv2.COLOR_RGB2LAB
        )

        lab[:, :, 0] = self.clahe.apply(
            lab[:, :, 0]
        )

        image = cv2.cvtColor(
            lab,
            cv2.COLOR_LAB2RGB
        )

        tensor = self.normalize(image)

        return tensor.unsqueeze(0)

    def extract_features(self, image):

        tensor = self.preprocess_image(image)

        tensor = tensor.to(self.device)

        with torch.inference_mode():

            features = self.model(tensor)

        features = features.cpu().numpy()

        if features.shape != (1, FEATURE_COUNT):

            raise ValueError(
                f"Expected 2048 features, got {features.shape}"
            )

        return features
