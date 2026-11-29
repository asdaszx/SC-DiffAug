# Evaluation commands

## Evaluate a checkpoint

Use the same manifest as training, or supply another labelled test set with separate tower groups. The command evaluates the rows marked `test` and saves `metrics.json` and `predictions.json` in a new directory.

```bash
python -m scdiffaug evaluate --checkpoint runs/train/seed-17/G4/classifier.pt --manifest data/locked.jsonl --device cuda --out runs/eval-g4
```

## Compare trained methods

To export across-seed metrics, pass the complete seed list from `run.json`. The reference must be a method present in the run. The real-data exporter needs at least two seeds, two held-out groups and test crops from all five classes.

```bash
python tools/export_results.py --run runs/train --manifest data/locked.jsonl --seeds 17 29 43 71 101 --reference B0 --out reports/train
```

`aggregate_metrics.csv` gives mean and sample standard deviation across seeds. `paired_comparisons.csv` gives differences from the reference in percentage points, with intervals and p-values from a paired bootstrap over groups. For a fixed-pool run, point `--run` at the backbone directory, such as `runs/backbones/convnext_tiny`. [Output files](../results/README.md)

## Rate generated images

Use `tools/audit_labels.py` to sample accepted candidates from one or more `audit.csv` files. Set `--per-class` to the number of available images you want to rate per class. The tool writes a blank rating form and a separate private ID mapping.

```bash
python tools/audit_labels.py template --candidates runs/train/seed-17/G4/audit.csv --classes ps zxst --per-class 10 --out audit/blind.csv
```

Give the raters images under the blind IDs. Enter both raters' binary scores for label correctness and structural plausibility in a copy of the form, set completed rows to `record_type=observation`, and save it as `audit/ratings.csv`.

```bash
python tools/audit_labels.py summarize --input audit/ratings.csv --out audit/summary.json
```
