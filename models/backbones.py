"""Model backbone implementations for federated learning."""

from typing import Optional, Tuple, Dict, Any
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models


SUPPORTED_MODELS = ['resnet50', 'vitb16', 'resnet18', 'resnet34']


def get_model(
    name: str,
    num_classes: int,
    pretrained: bool = False,
    **kwargs,
) -> nn.Module:
    """
    Get a model backbone by name.

    Args:
        name: Model name (resnet50, vitb16, etc.)
        num_classes: Number of output classes
        pretrained: Whether to use pretrained weights
        **kwargs: Additional model arguments

    Returns:
        PyTorch model
    """
    name = name.lower()

    if name == 'resnet50':
        return ResNet50Backbone(num_classes=num_classes, pretrained=pretrained, **kwargs)
    elif name == 'resnet18':
        return ResNet18Backbone(num_classes=num_classes, pretrained=pretrained, **kwargs)
    elif name == 'resnet34':
        return ResNet34Backbone(num_classes=num_classes, pretrained=pretrained, **kwargs)
    elif name in ['vitb16', 'vit_b_16', 'vit-b-16']:
        return ViTB16Backbone(num_classes=num_classes, pretrained=pretrained, **kwargs)
    else:
        raise ValueError(f"Model {name} not supported. Choose from {SUPPORTED_MODELS}")


class ResNet50Backbone(nn.Module):
    """ResNet-50 backbone for classification."""

    def __init__(
        self,
        num_classes: int,
        pretrained: bool = False,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.num_classes = num_classes

        # Load base model
        if pretrained:
            weights = models.ResNet50_Weights.IMAGENET1K_V2
            self.backbone = models.resnet50(weights=weights)
        else:
            self.backbone = models.resnet50(weights=None)

        # Get feature dimension
        self.feature_dim = self.backbone.fc.in_features

        # Replace classifier
        if dropout > 0:
            self.backbone.fc = nn.Sequential(
                nn.Dropout(p=dropout),
                nn.Linear(self.feature_dim, num_classes),
            )
        else:
            self.backbone.fc = nn.Linear(self.feature_dim, num_classes)

        # Temperature parameter for calibration
        self.temperature = nn.Parameter(torch.ones(1), requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass returning logits."""
        return self.backbone(x)

    def get_logits(self, x: torch.Tensor) -> torch.Tensor:
        """Get raw logits (before temperature scaling)."""
        return self.forward(x)

    def get_scaled_logits(self, x: torch.Tensor) -> torch.Tensor:
        """Get temperature-scaled logits."""
        logits = self.forward(x)
        return logits / self.temperature

    def get_probabilities(self, x: torch.Tensor, use_temperature: bool = True) -> torch.Tensor:
        """Get softmax probabilities."""
        if use_temperature:
            logits = self.get_scaled_logits(x)
        else:
            logits = self.get_logits(x)
        return F.softmax(logits, dim=-1)

    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        """Get features before the classifier."""
        # Forward through all layers except fc
        x = self.backbone.conv1(x)
        x = self.backbone.bn1(x)
        x = self.backbone.relu(x)
        x = self.backbone.maxpool(x)

        x = self.backbone.layer1(x)
        x = self.backbone.layer2(x)
        x = self.backbone.layer3(x)
        x = self.backbone.layer4(x)

        x = self.backbone.avgpool(x)
        x = torch.flatten(x, 1)
        return x

    def set_temperature(self, temperature: float):
        """Set temperature for calibration."""
        self.temperature.data = torch.tensor([temperature], device=self.temperature.device)


class ResNet18Backbone(nn.Module):
    """ResNet-18 backbone (smaller, faster)."""

    def __init__(
        self,
        num_classes: int,
        pretrained: bool = False,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.num_classes = num_classes

        if pretrained:
            weights = models.ResNet18_Weights.IMAGENET1K_V1
            self.backbone = models.resnet18(weights=weights)
        else:
            self.backbone = models.resnet18(weights=None)

        self.feature_dim = self.backbone.fc.in_features

        if dropout > 0:
            self.backbone.fc = nn.Sequential(
                nn.Dropout(p=dropout),
                nn.Linear(self.feature_dim, num_classes),
            )
        else:
            self.backbone.fc = nn.Linear(self.feature_dim, num_classes)

        self.temperature = nn.Parameter(torch.ones(1), requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    def get_logits(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward(x)

    def get_scaled_logits(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward(x) / self.temperature

    def get_probabilities(self, x: torch.Tensor, use_temperature: bool = True) -> torch.Tensor:
        if use_temperature:
            logits = self.get_scaled_logits(x)
        else:
            logits = self.get_logits(x)
        return F.softmax(logits, dim=-1)

    def set_temperature(self, temperature: float):
        self.temperature.data = torch.tensor([temperature], device=self.temperature.device)


class ResNet34Backbone(nn.Module):
    """ResNet-34 backbone."""

    def __init__(
        self,
        num_classes: int,
        pretrained: bool = False,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.num_classes = num_classes

        if pretrained:
            weights = models.ResNet34_Weights.IMAGENET1K_V1
            self.backbone = models.resnet34(weights=weights)
        else:
            self.backbone = models.resnet34(weights=None)

        self.feature_dim = self.backbone.fc.in_features

        if dropout > 0:
            self.backbone.fc = nn.Sequential(
                nn.Dropout(p=dropout),
                nn.Linear(self.feature_dim, num_classes),
            )
        else:
            self.backbone.fc = nn.Linear(self.feature_dim, num_classes)

        self.temperature = nn.Parameter(torch.ones(1), requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    def get_logits(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward(x)

    def get_scaled_logits(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward(x) / self.temperature

    def get_probabilities(self, x: torch.Tensor, use_temperature: bool = True) -> torch.Tensor:
        if use_temperature:
            logits = self.get_scaled_logits(x)
        else:
            logits = self.get_logits(x)
        return F.softmax(logits, dim=-1)

    def set_temperature(self, temperature: float):
        self.temperature.data = torch.tensor([temperature], device=self.temperature.device)


class ViTB16Backbone(nn.Module):
    """Vision Transformer B/16 backbone."""

    def __init__(
        self,
        num_classes: int,
        pretrained: bool = False,
        image_size: int = 224,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.image_size = image_size

        try:
            import timm
            # Use timm for ViT (more flexible)
            model_name = 'vit_base_patch16_224'
            self.backbone = timm.create_model(
                model_name,
                pretrained=pretrained,
                num_classes=num_classes,
                drop_rate=dropout,
            )
            self.feature_dim = self.backbone.head.in_features
            self.use_timm = True
        except ImportError:
            # Fall back to torchvision
            if pretrained:
                weights = models.ViT_B_16_Weights.IMAGENET1K_V1
                self.backbone = models.vit_b_16(weights=weights)
            else:
                self.backbone = models.vit_b_16(weights=None)

            self.feature_dim = self.backbone.heads.head.in_features
            self.backbone.heads.head = nn.Linear(self.feature_dim, num_classes)
            self.use_timm = False

        self.temperature = nn.Parameter(torch.ones(1), requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # ViT expects 224x224 images, resize if needed
        if x.shape[-1] != self.image_size:
            x = F.interpolate(x, size=(self.image_size, self.image_size), mode='bilinear', align_corners=False)
        return self.backbone(x)

    def get_logits(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward(x)

    def get_scaled_logits(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward(x) / self.temperature

    def get_probabilities(self, x: torch.Tensor, use_temperature: bool = True) -> torch.Tensor:
        if use_temperature:
            logits = self.get_scaled_logits(x)
        else:
            logits = self.get_logits(x)
        return F.softmax(logits, dim=-1)

    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        """Get CLS token features."""
        if x.shape[-1] != self.image_size:
            x = F.interpolate(x, size=(self.image_size, self.image_size), mode='bilinear', align_corners=False)

        if self.use_timm:
            return self.backbone.forward_features(x)[:, 0]  # CLS token
        else:
            # torchvision ViT
            x = self.backbone._process_input(x)
            n = x.shape[0]
            batch_class_token = self.backbone.class_token.expand(n, -1, -1)
            x = torch.cat([batch_class_token, x], dim=1)
            x = self.backbone.encoder(x)
            return x[:, 0]

    def set_temperature(self, temperature: float):
        self.temperature.data = torch.tensor([temperature], device=self.temperature.device)


class ModelWrapper(nn.Module):
    """
    Wrapper for models with additional calibration functionality.

    Supports:
    - Temperature scaling
    - Per-class temperature scaling
    - Prediction sets
    """

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model
        self.temperature = nn.Parameter(torch.ones(1), requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

    def predict(
        self,
        x: torch.Tensor,
        threshold: Optional[float] = None,
        return_sets: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """
        Make predictions with optional prediction sets.

        Args:
            x: Input tensor
            threshold: Confidence threshold for prediction sets
            return_sets: Whether to return prediction sets

        Returns:
            Dictionary with logits, probabilities, predictions, and optionally sets
        """
        logits = self.model(x)
        scaled_logits = logits / self.temperature
        probs = F.softmax(scaled_logits, dim=-1)
        preds = probs.argmax(dim=-1)

        result = {
            'logits': logits,
            'scaled_logits': scaled_logits,
            'probabilities': probs,
            'predictions': preds,
            'confidence': probs.max(dim=-1)[0],
        }

        if return_sets and threshold is not None:
            # Prediction set: all classes with probability >= threshold
            sets = (probs >= threshold).float()
            result['prediction_sets'] = sets
            result['set_sizes'] = sets.sum(dim=-1)

        return result

    def set_temperature(self, temperature: float):
        self.temperature.data = torch.tensor([temperature], device=self.temperature.device)
        if hasattr(self.model, 'set_temperature'):
            self.model.set_temperature(temperature)
