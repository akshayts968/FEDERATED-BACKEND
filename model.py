import torch
import torch.nn as nn
from torchvision import models


class BrainTumorCNN(nn.Module):
    """
    Multi-class medical image classifier backed by DenseNet-121 (or EfficientNet-B0)
    with Dropout for Monte Carlo Dropout uncertainty estimation.
    """

    def __init__(
        self,
        num_classes: int = 4,
        pretrained: bool = False,
        dropout_p: float = 0.3,
        arch: str = "densenet121",
    ):
        super().__init__()
        if arch == "efficientnet_b0":
            weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
            backbone = models.efficientnet_b0(weights=weights)
            in_features = backbone.classifier[1].in_features
            backbone.classifier = nn.Identity()
            self.conv_layers = backbone.features
        else:
            weights = models.DenseNet121_Weights.DEFAULT if pretrained else None
            backbone = models.densenet121(weights=weights)
            in_features = backbone.classifier.in_features
            backbone.classifier = nn.Identity()
            self.conv_layers = backbone.features

        self.backbone = backbone
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout_p),
            nn.Linear(in_features, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_p),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.backbone(x)
        return self.classifier(feats)


MODEL_REGISTRY = {
    "brain_tumor_mri": {
        "display_name": "Brain Tumor Classification",
        "modality": "Brain MRI",
        "arch": "densenet121",
        "in_channels": 3,
        "image_size": 224,
        "classes": ["glioma_tumor", "meningioma_tumor", "no_tumor", "pituitary_tumor"],
    },
    "lung_cancer_ct": {
        "display_name": "Lung Cancer CT Classification",
        "modality": "Chest CT",
        "arch": "densenet121",
        "in_channels": 3,
        "image_size": 224,
        "classes": ["adenocarcinoma", "large_cell", "squamous_cell", "normal"],
    },
    "breast_cancer_histo": {
        "display_name": "Breast Cancer Screening",
        "modality": "Histopathology / Mammogram",
        "arch": "efficientnet_b0",
        "in_channels": 3,
        "image_size": 224,
        "classes": ["benign", "malignant"],
    },
    "skin_cancer_lesion": {
        "display_name": "Skin Cancer / Melanoma Detection",
        "modality": "Dermoscopy",
        "arch": "efficientnet_b0",
        "in_channels": 3,
        "image_size": 224,
        "classes": [
            "melanoma",
            "nevus",
            "basal_cell",
            "actinic_keratosis",
            "benign_keratosis",
            "dermatofibroma",
            "vascular",
        ],
    },
}


def create_model(model_id: str = "brain_tumor_mri", pretrained: bool = False) -> nn.Module:
    """Factory function instantiating the architecture and class count for a registered disease."""
    cfg = MODEL_REGISTRY.get(model_id, MODEL_REGISTRY["brain_tumor_mri"])
    return BrainTumorCNN(
        num_classes=len(cfg["classes"]),
        pretrained=pretrained,
        arch=cfg.get("arch", "densenet121"),
    )


class ModalityGatekeeper(nn.Module):
    """
    Supervised binary/multi-modality gatekeeper trained to distinguish
    Brain MRI scans (class 0) from Other / Non-Brain-MRI images (class 1).
    """

    def __init__(self, num_modalities: int = 2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(4),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(32, num_modalities),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
