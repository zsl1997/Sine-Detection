"""Single-branch ResNet classifier; keeps the published backbone state keys."""

import torch
from torch import nn
from torchvision import models


class SineDetector(nn.Module):
    def __init__(self, base_model='resnet50', pretrained=False):
        super().__init__()
        builders = {
            'resnet18': (models.resnet18, models.ResNet18_Weights.IMAGENET1K_V1),
            'resnet50': (models.resnet50, models.ResNet50_Weights.IMAGENET1K_V1),
        }
        if base_model not in builders:
            raise ValueError(f'Unsupported backbone: {base_model!r}')
        builder, weights = builders[base_model]
        self.backbone = builder(weights=weights if pretrained else None)
        self.backbone.fc = nn.Linear(self.backbone.fc.in_features, 1)

    def forward(self, sine_patch):
        return self.backbone(sine_patch)


def load_checkpoint(path):
    """Read the official training checkpoint dictionary without arbitrary unpickling."""
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get('model'), dict):
        raise ValueError('Expected a Sine checkpoint containing a model state dictionary.')
    return checkpoint


def load_model(path, device='cpu'):
    checkpoint = load_checkpoint(path)
    model = SineDetector(checkpoint.get('config', {}).get('base_model', 'resnet50'))
    model.load_state_dict(checkpoint['model'], strict=True)
    return model.to(device).eval()
