"""Rebuild the two synthetic schematic frames and their crop annotations."""

import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parents[1] / "examples"
LABELS = ("zc", "ps", "wh", "zxqs", "zxst")
SIDE = 112


def loop(cx, cy, rx, ry, tilt, broken):
    result = []
    for i in range(64):
        t = 2 * math.pi * i / 64
        dx, dy = rx * math.cos(t), ry * math.sin(t)
        notch = 0.14 * max(0, 1 - abs(t - math.pi) / 0.48) if broken else 0
        result.append([round(cx + dx + notch, 5), round(cy + dy + tilt * dx, 5)])
    return result


def xy(points):
    return [(round(x * (SIDE - 1)), round(y * (SIDE - 1))) for x, y in points]


def frame(index):
    rng = np.random.default_rng(182 + index)
    frame = Image.new("RGB", (SIDE * len(LABELS), SIDE))
    records = []
    for col, label in enumerate(LABELS):
        y0 = 0.39 + (0.035 if index else 0)
        sky = np.array([113, 148, 146]) if index == 0 else np.array([140, 159, 166])
        texture = rng.normal(0, 4, (SIDE, SIDE, 1)) - np.linspace(0, 36, SIDE)[:, None, None]
        tile = Image.fromarray(np.uint8(np.clip(sky + texture, 0, 255)))
        d = ImageDraw.Draw(tile)
        d.line(xy([[0, 0.11], [1, 0.18]]), fill=(54, 63, 60), width=3)
        d.line(xy([[0, 0.86], [1, 0.78]]), fill=(89, 91, 81), width=7)
        d.rounded_rectangle(
            [(0.41 * SIDE, 0.22 * SIDE), (0.58 * SIDE, 0.85 * SIDE)], radius=7, fill=(107, 117, 113)
        )
        loops = []
        for j in (2, 1, 0):
            cy = y0 + 0.166 * j
            ring = loop(
                0.50,
                cy,
                0.31 - 0.027 * j,
                0.077,
                -0.10 if index else 0.08,
                j == 0 and label == "ps",
            )
            loops.append(ring)
            tone = (154, 132, 99) if label == "wh" else (213 - j * 9, 216 - j * 8, 204 - j * 8)
            d.polygon(xy(ring), fill=tone, outline=(76, 83, 77))
            if label == "wh":
                for _ in range(22):
                    xx, yy = rng.uniform(0.30, 0.69), rng.uniform(cy - 0.03, cy + 0.035)
                    d.point(xy([[xx, yy]])[0], fill=(77, 72, 52))
        guide = [[0.48, 0.21], [0.47, 0.30], [0.51, 0.39], [0.55, 0.47]]
        loose = [[0.48, 0.21], [0.64, 0.22], [0.71, 0.34], [0.66, 0.43], [0.55, 0.47]]
        wire = [] if label == "zxqs" else (loose if label == "zxst" else guide)
        if wire:
            d.line(xy(wire), fill=(51, 56, 60), width=3, joint="curve")
        frame.paste(tile, (col * SIDE, 0))
        g = {
            "contours": loops,
            "break_roi": [
                [0.12, y0 - 0.10],
                [0.31, y0 - 0.10],
                [0.31, y0 + 0.09],
                [0.12, y0 + 0.09],
            ],
            "wire": wire,
            "wire_guide": guide,
        }
        g["normal_roi"] = g["break_roi"]
        if label in {"ps", "zxst"}:
            g["repair_contours"] = [
                loop(0.50, y0 + 0.166 * j, 0.31 - 0.027 * j, 0.077,
                     -0.10 if index else 0.08, False)
                for j in (2, 1, 0)
            ]
            g["repair_wire"] = guide
            g["repair_roi"] = g["break_roi"] if label == "ps" else [
                [0.42, 0.15], [0.77, 0.15], [0.77, 0.53], [0.42, 0.53]
            ]
        records.append(
            {
                "id": f"frame{index + 1}-{label}",
                "image": f"frame{index + 1}.png",
                "label": label,
                "group": f"scene-{index + 1}",
                "split": "train" if index == 0 else "val",
                "origin": "demo",
                "box": [col * SIDE, 0, (col + 1) * SIDE, SIDE],
                "geometry": g,
            }
        )
    frame.save(HERE / f"frame{index + 1}.png")
    return records


def make_demo():
    HERE.mkdir(parents=True, exist_ok=True)
    rows = frame(0) + frame(1)
    (HERE / "manifest.jsonl").write_text(
        "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in rows), encoding="utf-8"
    )
    return HERE / "manifest.jsonl"


if __name__ == "__main__":
    print(make_demo())

