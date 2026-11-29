# Output files

For `train --out runs/train`, open `runs/train/run.json` for the effective settings, methods and seeds. Outputs for one classifier are in `runs/train/seed-<seed>/<method>/`.

| File | Contents |
|---|---|
| `classifier.pt` | Saved classifier for `predict` or `evaluate` when checkpoint saving is enabled |
| `predictions.json` | Test crop IDs, groups, labels and class probabilities |
| `metrics.json` | Per-class average precision, PR curves, confusion matrix, mAP and macro-F1 |
| `summary.json` | Training updates, accepted counts, training history and timings |
| `synthetic_train.jsonl` | Accepted image paths (relative to this directory) and their source IDs |
| `audit.csv` | Synthesis attempts and decisions. Filtered methods also record scores and rejection reasons. |

After running `tools/export_results.py`, open `aggregate_metrics.csv` in its output directory for the across-seed summary. Use `per_seed_metrics.csv` for individual fits and `paired_comparisons.csv` for differences between methods. [Export commands](../docs/RESULTS_AND_AUDIT.md)
