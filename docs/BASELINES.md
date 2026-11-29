# Training options

Pass one or more method IDs to `--methods`. Each run writes to a new output directory.

| ID | What it trains |
|---|---|
| `B0` | Classifier on original crops |
| `B1` | Classifier with standard image transforms |
| `B2` | Classifier with class weighting (`b2_loss` selects focal loss or weighted cross-entropy) |
| `B3`, `B3matched` | Rule-based local edits. `B3matched` adds target geometry, confusion-aware sourcing and quality filtering. |
| `cGAN`, `SDControlNet` | Conditional GAN and ControlNet inpainting baselines |
| `G0` → `G4` | Start with diffusion inpainting, then add mask guidance (G1), structural conditions (G2), confusion-aware routing and feature losses (G3), and candidate filtering (G4). |

For example, train three variants on the same split and seeds.

```bash
python -m scdiffaug train --manifest data/locked.jsonl --methods G2 G3 G4 --seeds 17 29 --device cuda --out runs/variants
```

## Reuse generated crops across backbones

After the [quick-start training run](../README.md), use its accepted G4 images to compare downstream classifiers. Supply the same manifest and seeds as the source run. Each backbone gets its own B0 and G4 outputs under `runs/backbones/`.

```bash
python -m scdiffaug fixed-pool --manifest data/locked.jsonl --pool-run runs/train --pool-method G4 --backbones resnet50 efficientnet_b3 convnext_tiny swin_t --device cuda --out runs/backbones
```

Use `python -m scdiffaug train --help` to see all method IDs and options.
