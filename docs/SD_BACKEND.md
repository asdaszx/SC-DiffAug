# 生成器配置

G4 默认使用 SD 1.5 Inpainting 和 ControlNet。训练机会从配置的模型标识加载基础权重。使用本地权重时，将下面的设置保存为 `data/local.json`，把 `model_id` 改为实际模型目录。

```json
{
  "sd": {
    "model_id": "/path/to/sd15-inpainting",
    "local_files_only": true
  }
}
```

```bash
python -m scdiffaug train --manifest data/locked.jsonl --config data/local.json --methods G4 --device cuda --out runs/local-g4
```

`--config` 只需包含要覆盖的字段。完全离线时，分类器还需要已缓存的 ImageNet 权重，或在 JSON 顶层设置 `"imagenet_init": false`。

| 设置 | 用途 |
|---|---|
| `sampling_steps`、`sd.guidance_scale` | DDIM 采样步数和引导强度，默认 50 和 7.5 |
| `synthetic_ratios` | 按各类真实训练样本数设定接收配额，默认 `zc` 0.2 倍、`ps` 2 倍、`zxst` 1 倍 |
| `filter.confidence` | 候选图像的目标类别置信度区间，默认 [0.65, 0.85] |
| `sd.aux_max_timestep` | 像素辅助损失的最高时间步。默认依据噪声调度器选取信号功率不低于噪声功率的区间。 |

## 用已有模型生成图像

使用训练时的清单和保存了检查点的种子目录。`--seed` 控制本轮采样。已接收图像的相对路径写入 `runs/generated/synthetic_train.jsonl`。

```bash
python -m scdiffaug generate --fitted runs/train/seed-17 --method G4 --manifest data/locked.jsonl --seed 23 --device cuda --out runs/generated
```

筛选未达到配额时，可在对应方法的 `summary.json` 查看各类接收数量，在 `audit.csv` 查看逐张拒绝原因。[输出文件](../results/README.md)
