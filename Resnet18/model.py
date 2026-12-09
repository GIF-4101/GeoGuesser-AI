
import torch
import torch.nn as nn
from torchvision import models


def build_model(num_classes=6, dropout_layers=2, dropout_prob=0.2, last_dropout=0.3):

    # ResNet-18 initialized with random weights
    model = models.resnet18(weights=None)
    
    # Ajouter le Dropout aux derniers blocs selon le nombre choisi
    layers = [model.layer1, model.layer2, model.layer3]

    for layer in layers[3 - dropout_layers:]:
        layer.add_module("dropout", nn.Dropout2d(p=dropout_prob))

    # Replace the final classification layer
    num_features = model.fc.in_features

    model.fc = nn.Sequential(
    nn.Dropout(p=last_dropout),
    nn.Linear(num_features, num_classes)
    )

    return model


if __name__ == "__main__":

    model = build_model(num_classes=6)

    # Test the architecture
    x = torch.randn(1, 3, 224, 224)

    output = model(x)

    print("Output shape:", output.shape)
    print("Number of parameters:", sum(p.numel() for p in model.parameters()))
