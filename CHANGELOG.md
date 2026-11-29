# Changelog

## 0.3.1

- Simplified the English and Chinese quick starts and documented the paths for checkpoints, accepted images and metric exports.

## 0.3.0

- Updated the ResNet50 training profile to AdamW, the per-target augmentation quotas and the five candidate-score weights.
- Measured background drift before compositing and feature diversity within each target class. Restricted decoded SD losses to low-noise steps and trained the feature regularizer on same-target batches.
- Exported paired group-bootstrap significance tests from recorded predictions.
- Documented the eight-method comparison, fixed-pool backbone experiment, cumulative ablation and independent image-rating workflow.

## 0.2.0-candidate

Upstream commit `54ba35b0cbf96e92a96a109380356a250bb43e99`.

- Added Stable Diffusion v1.5 Inpainting with ControlNet, DDIM sampling, and
  classifier-free guidance.
- Added separate HED-style edge and U-Net wire-skeleton predictors.
- Added broken-to-normal and loose-to-normal restoration with healthy target
  geometry.
- Set accepted augmentation budgets per target class.
- Added independently trained ConvNeXt-Tiny filtering and accepted-pool reuse
  across classifier backbones.
- Added metric export and expert-audit summaries.
