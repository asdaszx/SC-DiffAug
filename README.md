# SC-DiffAug

PyTorch tools for augmenting UAV inspection images and classifying insulator faults.

[中文使用说明](START_HERE_ZH.md)

## Install

From the repository root, use Python 3.10 and install the dependencies.

```bash
python -m pip install -r requirements-sd.txt
```

## Train on your images

Create `data/original.jsonl` with one record per crop. Give all views of the same tower the same `group`. The `split` command needs at least three groups. [Manifest fields and geometry](docs/DATA_FORMAT.md)

```bash
python -m scdiffaug split --manifest data/original.jsonl --out data/locked.jsonl
python -m scdiffaug train --manifest data/locked.jsonl --methods B0 G4 --device cuda --out runs/train
```

`B0` trains a classifier on the original crops. `G4` also trains a local image generator and uses accepted crops for augmentation. G4 reads geometry from the training manifest and loads SD 1.5 Inpainting weights. Accepted image paths are listed in `runs/train/seed-17/G4/synthetic_train.jsonl`. If you already have a split, pass its manifest directly to `train`. [Model settings](docs/SD_BACKEND.md) · [Training options](docs/BASELINES.md)

## Predict and export

Predict the five class probabilities for a cropped image using a saved classifier.

```bash
python -m scdiffaug predict --checkpoint runs/train/seed-17/G4/classifier.pt --image data/crop.jpg
```

Export metrics from the training run. Pass the same seeds used for training.

```bash
python tools/export_results.py --run runs/train --seeds 17 29 43 71 101 --reference B0 --out reports/train
```

[Output files](results/README.md) · [Evaluation commands](docs/RESULTS_AND_AUDIT.md) · [MIT license](LICENSE)
