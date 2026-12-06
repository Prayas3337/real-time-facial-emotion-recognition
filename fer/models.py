"""CNN and MobileNetV2 model factories."""
import torch
from torch import nn
from torchvision import models

class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, dropout):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
                                 nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True),
                                 nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
                                 nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True),
                                 nn.MaxPool2d(2), nn.Dropout2d(dropout))
    def forward(self, x): return self.net(x)

class CustomCNN(nn.Module):
    def __init__(self, num_classes=7):
        super().__init__()
        self.features = nn.Sequential(ConvBlock(1, 32, .10), ConvBlock(32, 64, .15),
                                      ConvBlock(64, 128, .20), ConvBlock(128, 256, .25),
                                      nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.classifier = nn.Sequential(nn.Linear(256, 128), nn.ReLU(inplace=True),
                                        nn.Dropout(.4), nn.Linear(128, num_classes))
    def forward(self, x): return self.classifier(self.features(x))

class MobileNetFER(nn.Module):
    """ImageNet MobileNetV2 adapted to grayscale FER images."""
    def __init__(self, num_classes=7, pretrained=True):
        super().__init__()
        weights = models.MobileNet_V2_Weights.DEFAULT if pretrained else None
        self.network = models.mobilenet_v2(weights=weights)
        old = self.network.features[0][0]
        first = nn.Conv2d(1, old.out_channels, old.kernel_size, old.stride, old.padding,
                          bias=False)
        with torch.no_grad(): first.weight.copy_(old.weight.mean(dim=1, keepdim=True))
        self.network.features[0][0] = first
        self.network.classifier[1] = nn.Linear(self.network.last_channel, num_classes)
        self.freeze_features()
    def freeze_features(self):
        for p in self.network.features.parameters(): p.requires_grad = False
        for p in self.network.classifier.parameters(): p.requires_grad = True
    def unfreeze_last_blocks(self, count=3):
        for p in self.network.features.parameters(): p.requires_grad = False
        for block in list(self.network.features.children())[-count:]:
            for p in block.parameters(): p.requires_grad = True
    def forward(self, x): return self.network(x)

def build_model(name: str, pretrained=True):
    key = name.lower()
    if key == "cnn": return CustomCNN()
    if key in {"mobilenet", "mobilenet_v2"}: return MobileNetFER(pretrained=pretrained)
    raise ValueError(f"Unknown model {name!r}; choose cnn or mobilenet")

