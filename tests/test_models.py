import torch
from fer.models import CustomCNN, MobileNetFER
from fer.losses import FocalLoss

def test_cnn_output_shape():
    assert CustomCNN()(torch.zeros(2,1,48,48)).shape==(2,7)

def test_focal_loss_is_finite():
    loss=FocalLoss(torch.ones(7))(torch.randn(3,7),torch.tensor([0,1,2]))
    assert torch.isfinite(loss)

def test_mobilenet_freeze_and_unfreeze():
    model=MobileNetFER(pretrained=False)
    assert not any(p.requires_grad for p in model.network.features.parameters())
    assert all(p.requires_grad for p in model.network.classifier.parameters())
    model.unfreeze_last_blocks(2)
    assert any(p.requires_grad for p in model.network.features[-1].parameters())

