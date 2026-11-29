# Data format

Use a UTF-8 JSONL manifest with one record per crop. Image and mask paths are relative to the manifest. For a full frame, supply one row and bounding box per insulator.

| Field | Value |
|---|---|
| `id` | Unique crop identifier (string) |
| `image` | Path to the image file |
| `label` | `zc` normal, `ps` broken, `wh` polluted, `zxqs` missing tie wire, or `zxst` loose tie wire |
| `group` | Tower or acquisition group identifier (string). All views of the same tower or frame share one group. |
| `box` | Optional integer pixel bounds `[left, top, right, bottom]`. Omit to use the full image. |
| `split` | `train`, `val` or `test`. May be omitted before running `split`. |
| `origin` | Defaults to `real` for input inspection images. |

`split` assigns whole groups to train, validation and test, targeting 81%, 10% and 9% of the crops. Reuse the resulting manifest for subsequent runs.

## Geometry for generation

B0 uses the image and class label. For G4, add `geometry` on training crops used to fit the structural predictors and generator. Geometry coordinates are `[x, y]` in the range 0–1, relative to the cropped region.

| Field inside `geometry` | Use |
|---|---|
| `contours`, `wire` | Observed body polygons (at least three points each) and wire polyline (at least two points). Use `[]` for a known absent wire. |
| `break_roi`, `break_target` | Breakage edit polygon and optional target body polygons. |
| `wire_guide`, `wire_target`, `wire_roi` | Attachment guide for a missing wire, optional target wire and optional edit polygon. |
| `normal_roi` | Local reconstruction region on a normal crop. `break_roi` or `wire_roi` can also supply this region. |
| `repair_roi`, `repair_contours`, `repair_wire` | Edit region and intended healthy geometry for restoring a defect. Include all three. Restoring a loose wire requires a nonempty target wire. |

Supply observed geometry for eligible real training examples of each enabled target class. To use an existing binary edge mask, set the optional top-level `edge_mask` to a mask aligned to the full frame. The loader applies the same crop to both files.
