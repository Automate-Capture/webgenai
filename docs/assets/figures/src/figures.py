#!/usr/bin/env python3
"""Figures for the README. Run: python3 figures.py  (writes next to this folder)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from figkit import Fig  # noqa: E402

OUT = Path(__file__).resolve().parent.parent


def patches() -> Fig:
    """One synthetic image: heuristic labels, the 128 px patch grid, the classifier."""
    f = Fig(
        800, 458,
        "A synthetic 400 by 300 mockup is labelled by a brightness heuristic, cut into twelve "
        "128 pixel patches, and a small convolutional classifier is trained to name each patch "
        "nav, card or footer. For image one, the training label and the classifier's output are "
        "the same grid, and all fifty generated images give that same grid, so the classifier "
        "reproduces a fixed pattern rather than detecting layout.",
    )
    f.tag(20, 22, "One synthetic image, end to end")
    w, gap, x0, y, h = 170, 24, 20, 36, 56
    items = [
        ("Synthetic image", "dataset_generator.py", "plain",
         "400 x 300 px with header, sidebar and footer bands at fixed positions and random brightness."),
        ("Heuristic labels", "layout_detector.py", "plain",
         "A copy of design2web's brightness detector gives four regions. Its output is the training label."),
        ("Classifier", "ComponentClassifier", "accent",
         "Takes one 128 x 128 patch and says header, nav, card or footer. Adam, cross-entropy, 10 epochs."),
        ("Regions", "predict_image_layout", "plain",
         "Bounding box of each class on the patch grid, so edges fall on multiples of 128 px."),
    ]
    ids = []
    for i, (t, s, k, n) in enumerate(items):
        x = x0 + i * (w + gap)
        f.box(x, y, w, h, t, s, kind=k, id=f"b{i}")
        f.text(x + 2, y + h + 22, n, "note", width=w - 4)
        ids.append(f"b{i}")
    for a, b in zip(ids, ids[1:]):
        f.link(a, b)

    f.group(20, 236, 760, 176, "the twelve patches of img_001.png: label and prediction", id="grid")
    grid = [["nav", "card", "card", "card"], ["nav", "card", "card", "card"], ["footer"] * 4]
    gx, gy, bw, bh, g = 36, 262, 84, 34, 6
    for r, row in enumerate(grid):
        for c, name in enumerate(row):
            f.box(gx + c * (bw + g), gy + r * (bh + g), bw, bh, name,
                  kind="plain" if name == "card" else "surface", id=f"p{r}{c}")
    f.text(430, 276, "Label and prediction match in all 12 patches.", "say", width=330)
    f.text(430, 302, "All 50 images from DatasetGenerator(seed=42) give this same grid, and no patch is "
           "ever labelled header: the 45 px header band covers less of a patch than the content.",
           "note", width=330)
    f.text(430, 366, "A high validation accuracy here shows only that the fixed grid was learned.",
           "note", width=330)
    f.text(20, 440, "The classifier imitates the heuristic that made its labels, at 128 px resolution.", "say")
    return f


if __name__ == "__main__":
    print(patches().save(OUT / "patches"))
