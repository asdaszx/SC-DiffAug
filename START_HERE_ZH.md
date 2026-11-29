# SC-DiffAug 使用说明

用自己的无人机巡检图像训练绝缘子故障分类器，也可以生成局部缺陷图像做数据增强。

## 安装

在仓库根目录使用 Python 3.10 安装依赖。

```bash
python -m pip install -r requirements-sd.txt
```

## 准备数据并训练

建立 `data/original.jsonl`，每行对应一个裁剪区域，同一输电塔的所有图像使用相同的 `group`。自动划分至少需要三个组。已有训练、验证和测试划分时，可直接执行第二条命令。[数据和标注字段](docs/DATA_FORMAT.md)

```bash
python -m scdiffaug split --manifest data/original.jsonl --out data/locked.jsonl
python -m scdiffaug train --manifest data/locked.jsonl --methods B0 G4 --device cuda --out runs/train
```

`B0` 用原始图像训练分类器。只训练分类器时填 `--methods B0`。`G4` 会生成并筛选增强图像，需要训练图像的几何标注和 SD 1.5 Inpainting 权重。已接收图像的路径列在 `runs/train/seed-17/G4/synthetic_train.jsonl`。[模型配置](docs/SD_BACKEND.md) · [其他训练选项](docs/BASELINES.md)

## 预测并导出指标

将 `data/crop.jpg` 换成自己的裁剪图像。如果只训练了 B0，请把检查点路径中的 `G4` 改为 `B0`。预测命令输出五个类别的概率。

```bash
python -m scdiffaug predict --checkpoint runs/train/seed-17/G4/classifier.pt --image data/crop.jpg
```

用本次训练保存的预测导出统计表。下列命令使用默认的五个种子，自定义训练种子时请同步修改 `--seeds`。

```bash
python tools/export_results.py --run runs/train --seeds 17 29 43 71 101 --reference B0 --out reports/train
```

模型和逐图预测在 `runs/train/seed-17/G4/` 等对应目录中，导出的 CSV 在 `reports/train/`。[输出文件说明](results/README.md) · [评估命令](docs/RESULTS_AND_AUDIT.md)
