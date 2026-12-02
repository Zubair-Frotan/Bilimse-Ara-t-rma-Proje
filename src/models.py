"""Modeller: sıfırdan küçük CNN ve ImageNet-1k ön-eğitimli dört mimari.

Tüm ön-eğitimli ağırlıklar yalnızca ImageNet-1k ile eğitilmiştir; böylece mimari
farkı ön-eğitim verisi farkıyla karışmaz (Kornblith vd., 2019; Steiner vd., 2022).
"""
from __future__ import annotations

import torch
import torch.nn as nn

from . import config as C

WEIGHT_IDS = {
    "small_cnn": "rastgele başlatma",
    "resnet18": "torchvision ResNet18_Weights.IMAGENET1K_V1",
    "resnet50": "torchvision ResNet50_Weights.IMAGENET1K_V1",
    "efficientnet_b0": "torchvision EfficientNet_B0_Weights.IMAGENET1K_V1",
    "vit_s16": "timm vit_small_patch16_224.augreg_in1k",
}


class SmallCNN(nn.Module):
    """4 blok × (conv3×3–BN–ReLU)×2 + maxpool; GAP + doğrusal başlık (~1,2 M parametre)."""

    def __init__(self, num_classes=C.NUM_CLASSES, widths=(32, 64, 128, 256)):
        super().__init__()
        layers, cin = [], 3
        for w in widths:
            layers += [nn.Conv2d(cin, w, 3, padding=1, bias=False), nn.BatchNorm2d(w),
                       nn.ReLU(inplace=True),
                       nn.Conv2d(w, w, 3, padding=1, bias=False), nn.BatchNorm2d(w),
                       nn.ReLU(inplace=True), nn.MaxPool2d(2)]
            cin = w
        self.features = nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.head = nn.Linear(cin, num_classes)

    def forward(self, x):
        return self.head(self.features(x))


def build(name: str, num_classes: int = C.NUM_CLASSES):
    """Döndürür: (model, head_module, input_size, (mean, std) veya None)."""
    if name == "small_cnn":
        m = SmallCNN(num_classes)
        return m, m.head, 64, None  # normalizasyon eğitim istatistikleriyle (data.channel_stats)
    import torchvision.models as tvm
    if name == "resnet18":
        m = tvm.resnet18(weights=tvm.ResNet18_Weights.IMAGENET1K_V1)
        m.fc = nn.Linear(m.fc.in_features, num_classes)
        head = m.fc
    elif name == "resnet50":
        m = tvm.resnet50(weights=tvm.ResNet50_Weights.IMAGENET1K_V1)
        m.fc = nn.Linear(m.fc.in_features, num_classes)
        head = m.fc
    elif name == "efficientnet_b0":
        m = tvm.efficientnet_b0(weights=tvm.EfficientNet_B0_Weights.IMAGENET1K_V1)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, num_classes)
        head = m.classifier[1]
    elif name == "vit_s16":
        import timm
        m = timm.create_model("vit_small_patch16_224.augreg_in1k", pretrained=True,
                              num_classes=num_classes)
        head = m.head
    else:
        raise ValueError(name)
    return m, head, 224, (C.IMAGENET_MEAN, C.IMAGENET_STD)


def feature_extractor(name: str):
    """Doğrusal sondalama için başlığı kaldırılmış, dondurulmuş omurga.

    Döndürür: (model, feature_dim). Model eval() modundadır (BN istatistikleri sabit).
    """
    m, head, _, _ = build(name)
    dim = head.in_features
    if name in ("resnet18", "resnet50"):
        m.fc = nn.Identity()
    elif name == "efficientnet_b0":
        m.classifier = nn.Identity()  # dropout dahil kaldırılır
    elif name == "vit_s16":
        m.reset_classifier(0)
    for p in m.parameters():
        p.requires_grad_(False)
    return m.eval(), dim


def count_params(model) -> tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


@torch.no_grad()
def forward_gflops(model, size: int, device) -> float:
    """Tek görüntü için ileri geçiş GFLOP'u (torch.utils.flop_counter; 1 MAC = 2 FLOP)."""
    try:
        from torch.utils.flop_counter import FlopCounterMode
        was_training = model.training
        model.eval()
        x = torch.zeros(1, 3, size, size, device=device)
        with FlopCounterMode(display=False) as fc:
            model(x)
        model.train(was_training)
        return fc.get_total_flops() / 1e9
    except Exception as e:  # noqa: BLE001
        print(f"GFLOPs hesaplanamadı: {e}")
        return float("nan")
