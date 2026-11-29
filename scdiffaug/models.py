"""Differentiable structural priors, task classifiers, and the demo pixel U-Net."""

import math

import torch
import torch.nn.functional as F
from torch import nn
from torchvision import models

from . import CLASSES


def freeze(module):
    return module.eval().requires_grad_(False)


class StructuralDetector(nn.Module):
    """VGG HED stages, five supervised side outputs, and learned fusion for each task."""

    def __init__(self, width=64):
        super().__init__()
        self.stages = nn.ModuleList()
        self.edge_sides = nn.ModuleList()
        self.wire_sides = nn.ModuleList()
        cin = 3
        for level, (multiple, depth) in enumerate(zip((1, 2, 4, 8, 8), (2, 2, 3, 3, 3))):
            channels = width * multiple
            layers = [nn.MaxPool2d(2, ceil_mode=True)] if level else []
            for _ in range(depth):
                layers.extend([nn.Conv2d(cin, channels, 3, padding=1), nn.ReLU()])
                cin = channels
            self.stages.append(nn.Sequential(*layers))
            self.edge_sides.append(nn.Conv2d(channels, 1, 1))
            self.wire_sides.append(nn.Conv2d(channels, 1, 1))
        self.fuse_edge = nn.Conv2d(5, 1, 1)
        self.fuse_wire = nn.Conv2d(5, 1, 1)
        for layer in (self.fuse_edge, self.fuse_wire):
            nn.init.constant_(layer.weight, 0.2)
            nn.init.zeros_(layer.bias)

    def logits(self, rgb):
        x = rgb * 2 - 1
        edges, wires = [], []
        for stage, edge, wire in zip(self.stages, self.edge_sides, self.wire_sides):
            x = stage(x)
            edges.append(
                F.interpolate(edge(x), size=rgb.shape[-2:], mode="bilinear", align_corners=False)
            )
            wires.append(
                F.interpolate(wire(x), size=rgb.shape[-2:], mode="bilinear", align_corners=False)
            )
        edges.append(self.fuse_edge(torch.cat(edges, dim=1)))
        wires.append(self.fuse_wire(torch.cat(wires, dim=1)))
        return edges, wires

    def forward(self, rgb):
        edge, wire = self.logits(rgb)
        return edge[-1].sigmoid(), wire[-1].sigmoid()


class HED(nn.Module):
    """Five VGG-style stages with deep side supervision and a learned edge fusion.

    This implements the HED topology. Training here uses the provided training
    annotations, not undisclosed pretrained HED weights.
    """

    def __init__(self, width=64):
        super().__init__()
        self.stages = nn.ModuleList()
        self.sides = nn.ModuleList()
        cin = 3
        for level, (multiple, depth) in enumerate(zip((1, 2, 4, 8, 8), (2, 2, 3, 3, 3))):
            channels = width * multiple
            layers = [nn.MaxPool2d(2, ceil_mode=True)] if level else []
            for _ in range(depth):
                layers.extend([nn.Conv2d(cin, channels, 3, padding=1), nn.ReLU()])
                cin = channels
            self.stages.append(nn.Sequential(*layers))
            self.sides.append(nn.Conv2d(channels, 1, 1))
        self.fuse = nn.Conv2d(5, 1, 1)
        nn.init.constant_(self.fuse.weight, 0.2)
        nn.init.zeros_(self.fuse.bias)

    def logits(self, rgb):
        x, sides = rgb * 2 - 1, []
        for stage, head in zip(self.stages, self.sides):
            x = stage(x)
            sides.append(F.interpolate(head(x), rgb.shape[-2:], mode="bilinear", align_corners=False))
        return sides + [self.fuse(torch.cat(sides, dim=1))]


class WireUNet(nn.Module):
    """Separate U-Net predicting a wire centerline; it shares no HED weights."""

    def __init__(self, width=32):
        super().__init__()

        def block(cin, cout):
            return nn.Sequential(
                nn.Conv2d(cin, cout, 3, padding=1), nn.ReLU(),
                nn.Conv2d(cout, cout, 3, padding=1), nn.ReLU(),
            )

        self.enc1 = block(3, width)
        self.enc2 = block(width, width * 2)
        self.enc3 = block(width * 2, width * 4)
        self.mid = block(width * 4, width * 8)
        self.dec3 = block(width * 12, width * 4)
        self.dec2 = block(width * 6, width * 2)
        self.dec1 = block(width * 3, width)
        self.out = nn.Conv2d(width, 1, 1)

    def forward(self, rgb):
        a = self.enc1(rgb * 2 - 1)
        b = self.enc2(F.max_pool2d(a, 2))
        c = self.enc3(F.max_pool2d(b, 2))
        h = self.mid(F.max_pool2d(c, 2))
        for skip, block in ((c, self.dec3), (b, self.dec2), (a, self.dec1)):
            h = block(torch.cat([F.interpolate(h, skip.shape[-2:], mode="bilinear", align_corners=False), skip], 1))
        return self.out(h)


class HEDWireUNet(nn.Module):
    """Two independently parameterized networks, frozen after prior fitting."""

    def __init__(self, edge_width=64, wire_width=32):
        super().__init__()
        self.edge = HED(edge_width)
        self.wire = WireUNet(wire_width)

    def logits(self, rgb):
        return self.edge.logits(rgb), [self.wire(rgb)]

    def forward(self, rgb):
        edges, wires = self.logits(rgb)
        return edges[-1].sigmoid(), wires[-1].sigmoid()


def structural_model(cfg):
    backend = cfg.get("structural_backend", "hed_unet")
    if backend == "hed_unet":
        return HEDWireUNet(cfg["hed_width"], cfg.get("wire_width", 32))
    if backend == "shared_hed_demo":
        return StructuralDetector(cfg["hed_width"])
    raise ValueError(f"Unknown structural_backend: {backend}")


class Classifier(nn.Module):
    def __init__(self, name, pretrained=False):
        super().__init__()
        if name == "tiny":
            self.encoder = nn.Sequential(
                nn.Conv2d(3, 16, 5, stride=2, padding=2),
                nn.SiLU(),
                nn.Conv2d(16, 32, 3, stride=2, padding=1),
                nn.SiLU(),
                nn.AdaptiveAvgPool2d((2, 2)),
                nn.Flatten(),
            )
            dim = 128
        else:
            constructors = {
                "resnet50": models.resnet50,
                "efficientnet_b0": models.efficientnet_b0,
                "efficientnet_b3": models.efficientnet_b3,
                "convnext_tiny": models.convnext_tiny,
                "swin_t": models.swin_t,
            }
            ctor = constructors[name]
            self.encoder = ctor(
                weights=models.get_model_weights(ctor).DEFAULT if pretrained else None
            )
            if name == "resnet50":
                dim = self.encoder.fc.in_features
                self.encoder.fc = nn.Identity()
            elif name == "swin_t":
                dim = self.encoder.head.in_features
                self.encoder.head = nn.Identity()
            else:
                dim = self.encoder.classifier[-1].in_features
                self.encoder.classifier[-1] = nn.Identity()
        self.head = nn.Linear(dim, len(CLASSES))
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, rgb):
        f = self.encoder((rgb - self.mean) / self.std)
        return self.head(f), F.normalize(f, dim=1)


class Residual(nn.Module):
    def __init__(self, cin, cout, embed_dim):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1)
        self.norm1 = nn.GroupNorm(math.gcd(8, cin), cin)
        self.norm2 = nn.GroupNorm(math.gcd(8, cout), cout)
        self.emb = nn.Linear(embed_dim, 2 * cout)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, embed):
        h = self.conv1(F.silu(self.norm1(x)))
        scale, shift = self.emb(embed)[:, :, None, None].chunk(2, 1)
        h = self.norm2(h) * (1 + scale) + shift
        return self.skip(x) + self.conv2(F.silu(h))


class Denoiser(nn.Module):
    """Time/label conditioning with a multiscale encoder for mask, soft mask, e, r, k."""

    def __init__(self, width):
        super().__init__()
        self.register_buffer("frequencies", torch.exp(-math.log(10000) * torch.arange(16) / 15))
        em = width * 4
        self.time = nn.Sequential(nn.Linear(32, em), nn.SiLU(), nn.Linear(em, em))
        self.label = nn.Embedding(len(CLASSES), em)
        self.stem = nn.Conv2d(6, width, 3, padding=1)
        self.control = nn.ModuleList(
            [
                nn.Conv2d(5, width, 3, padding=1),
                nn.Conv2d(width, width * 2, 3, stride=2, padding=1),
                nn.Conv2d(width * 2, width * 4, 3, stride=2, padding=1),
            ]
        )
        self.enc1 = Residual(width, width, em)
        self.down1 = nn.Conv2d(width, width * 2, 4, stride=2, padding=1)
        self.enc2 = Residual(width * 2, width * 2, em)
        self.down2 = nn.Conv2d(width * 2, width * 4, 4, stride=2, padding=1)
        self.mid = Residual(width * 4, width * 4, em)
        self.dec2 = Residual(width * 6, width * 2, em)
        self.dec1 = Residual(width * 3, width, em)
        self.out = nn.Sequential(
            nn.GroupNorm(math.gcd(8, width), width), nn.SiLU(), nn.Conv2d(width, 3, 3, padding=1)
        )

    def forward(self, noisy, time, source, controls, label):
        angles = time.float()[:, None] * self.frequencies[None]
        emb = self.time(torch.cat((angles.sin(), angles.cos()), 1)) + self.label(label)
        c1 = self.control[0](controls)
        c2 = self.control[1](F.silu(c1))
        c3 = self.control[2](F.silu(c2))
        x = self.stem(torch.cat((noisy, source), 1))
        s1 = self.enc1(x + c1, emb)
        s2 = self.enc2(self.down1(s1) + c2, emb)
        mid = self.mid(self.down2(s2) + c3, emb)
        u2 = self.dec2(
            torch.cat([F.interpolate(mid, size=s2.shape[-2:], mode="nearest"), s2], 1), emb
        )
        u1 = self.dec1(
            torch.cat([F.interpolate(u2, size=s1.shape[-2:], mode="nearest"), s1], 1), emb
        )
        return self.out(u1)

