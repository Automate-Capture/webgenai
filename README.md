# WebGenAI

WebGenAI trains a small convolutional network to label 128 x 128 pixel patches of a page mockup as header, nav, card or footer, and rebuilds the page's layout regions from those labels.

**Status.** An experimental implementation, run from a source checkout. It does not generate web components or HTML. Its output is a dictionary of four rectangles. It is trained only on synthetic images whose labels come from a brightness heuristic, and no trained model or result file is in the repository.

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](pyproject.toml)
[Documentation](https://automate-capture.github.io/webgenai/)

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/figures/patches-dark.svg">
    <img src="docs/assets/figures/patches-light.svg" alt="A synthetic 400 by 300 mockup is labelled by a brightness heuristic, cut into twelve 128 pixel patches, and a small convolutional classifier is trained to name each patch nav, card or footer. For image one, the training label and the classifier's output are the same grid, and all fifty generated images give that same grid, so the classifier reproduces a fixed pattern rather than detecting layout." width="820">
  </picture>
</p>

The question the code asks is whether a learned detector can replace the fixed brightness rules in [design2web](https://github.com/Automate-Capture/design2web) for finding the header, sidebar, content area and footer of a mockup. `DatasetGenerator` draws a 400 x 300 image with a header band, a sidebar band, a footer band and a content area at random brightness, then labels it with `detect_layout_regions`. That function is a copy of design2web's detector, in `sources/38c98b3d/layout_detector.py`, and its output is the "ground truth". `ModelTrainer` cuts each image into 128 x 128 patches (12 per image, zero-padded at the edges), gives each patch the class of the region that covers most of it, and trains `ComponentClassifier` (two convolution layers and two linear layers, 4 outputs) with Adam and cross-entropy. `ComponentClassifierInference.predict_image_layout` classifies every patch and returns, for each class, the bounding box of its patches. The result has design2web's region format, so a box edge always falls on a multiple of 128 pixels.

**What a result means.** The generator makes the same layout every time, in fixed proportions, so all 50 images from `DatasetGenerator(seed=42)` give the same 12 labels (`nav, card, card, card / nav, card, card, card / footer x4`). This comes from running the generator. The `header` class never occurs, because the 45 px header band covers less of its patch than the content under it. A classifier that learns this grid will score close to 100% on the validation split, which is a random 20% of patches, whatever it has learned about layouts: in one CPU run (50 images, 10 epochs) validation accuracy reached 1.0 at epoch 6. That run is not recorded in the repository, and the number is not evidence that the model finds layout in a real mockup. `ane_design_model.benchmark` compares the model with the heuristic that produced its labels and reports the heuristic's accuracy as 1.0, and its "ANE" latency is an estimate that assumes a 3.5x speed-up on the CPU time, not a measurement. No real mockup was tested.

**"ANE".** The package is named for the Apple Neural Engine. `inference.py` calls `ane_forward_pass` from the separate [ane-trainer](https://github.com/Automate-Capture/ane-trainer) package if it is installed on Apple Silicon, and otherwise uses PyTorch on the CPU. That repository says nothing in it runs on the Neural Engine yet. This path is untested.

**Part of a small set.** Its region format and its labels come from [design2web](https://github.com/Automate-Capture/design2web). [design-genai](https://github.com/Automate-Capture/design-genai) and [design-loop-ai](https://github.com/Automate-Capture/design-loop-ai) also use that region format, but nothing here calls them and they do not call this repository.

## Install

The repository is not on PyPI. Clone it and install NumPy, PyTorch and Pillow:

```bash
git clone https://github.com/Automate-Capture/webgenai.git
cd webgenai
pip install numpy torch pillow
```

The repository is `webgenai`; the Python package is `ane_design_model`. Run Python from the checkout, Python 3.10 or later. `pip install -e .` from the checkout also works (checked with `--no-deps`); the package list in `pyproject.toml` names `ane_design_model` explicitly because the project name differs.

## Try it

This generates 50 synthetic images and trains for 10 epochs. The model is small enough for a CPU; the one run described below used a CPU with two threads.

```python
from ane_design_model.dataset_generator import DatasetGenerator
from ane_design_model.model_trainer import ModelTrainer

generator = DatasetGenerator(seed=42)
labels = generator.generate_dataset(count=50, output_dir="./dataset")   # images/ and labels.json

trainer = ModelTrainer(batch_size=16, epochs=10, learning_rate=0.001)
metrics = trainer.train(dataset_dir="./dataset", output_path="./model.pt")
print(metrics)   # {'train_loss': ..., 'val_accuracy': ..., 'epochs_trained': 10}
```

Then run the trained model on an image:

```python
import numpy as np
from PIL import Image

from ane_design_model.inference import ComponentClassifierInference

engine = ComponentClassifierInference(model_path="./model.pt")

image = np.array(Image.open("./dataset/images/img_001.png"))       # (300, 400, 3) uint8
print(engine.predict_image_layout(image))
# {'header': None,
#  'sidebar': {'x': 0, 'y': 0, 'width': 128, 'height': 256},
#  'content': {'x': 128, 'y': 0, 'width': 272, 'height': 256},
#  'footer': {'x': 0, 'y': 256, 'width': 400, 'height': 44}}

patch = np.random.randint(0, 255, (128, 128, 3), dtype=np.uint8)
print(engine.predict_patch_class(patch))                            # 0 header, 1 nav, 2 card, 3 footer
```

The printed regions are from that run. Every edge is a multiple of 128 pixels, the sidebar and content boxes stop at y = 256 although the sidebar band in the image runs the full height, and there is no header, all of which follows from the label grid above. Another run may differ in detail.

The dataset can also be generated from the command line, and the model compared with the heuristic:

```bash
python -m ane_design_model.dataset_generator --count 50 --output ./dataset --seed 42
python -m ane_design_model.benchmark --model ./model.pt --dataset ./dataset --output ./benchmark_results.json
```

In one CPU run on the 50-image dataset above, the benchmark reported accuracy 1.0 for both the model and the heuristic, a model file of 8,470,001 bytes, and an "ANE" latency that is the CPU time divided by the assumed 3.5.

## Reference

### API

| Name | What it is |
|---|---|
| `ane_design_model.model.ComponentClassifier` | `nn.Module`. Input `(batch, 3, 128, 128)` float32 in [0, 1]; output `(batch, 4)` logits for header, nav, card, footer |
| `ane_design_model.model.create_model()` | Returns a new `ComponentClassifier` |
| `ane_design_model.dataset_generator.DatasetGenerator(seed=42)` | `generate_synthetic_image(index)` returns a `(300, 400, 3)` uint8 array; `generate_dataset(count, output_dir)` writes `images/img_NNN.png` and `labels.json` and returns the labels |
| `ane_design_model.model_trainer.ModelTrainer(batch_size=16, epochs=10, learning_rate=0.001, device=None)` | `train(dataset_dir, output_path, verbose=True)` saves the weights and returns `train_loss`, `val_accuracy`, `epochs_trained` |
| `ane_design_model.inference.ComponentClassifierInference(model_path, device=None)` | `predict_patch_class(patch)`, `predict_batch(patches)`, `predict_image_layout(image)` |
| `ane_design_model.ml_layout_detector.ml_detect_layout_regions(image, model_path="./model.pt")` | Same signature and result as design2web's `detect_layout_regions`, using the model |
| `ane_design_model.benchmark` | `benchmark_accuracy`, `benchmark_latency`; CLI flags `--model`, `--dataset`, `--output` |
| `ane_design_model.COMPONENT_CLASSES`, `get_component_class(name)`, `get_region_name(id)` | `{"header": 0, "nav": 1, "card": 2, "footer": 3}` and lookups (`"sidebar"` and `"content"` are accepted as names) |

### Repository layout

```
ane_design_model/    the package: model, dataset_generator, model_trainer, inference,
                     ml_layout_detector, benchmark
sources/38c98b3d/    copies of design2web's layout_detector.py and types.py
tests/               pytest tests
docs/                MkDocs site source
paper/               write-up (see below)
docs/assets/figures/ the figure above, and src/figures.py that rebuilds it
```

### The paper in this repository

`paper/WebGenAI-Young2026.pdf` (source `paper/main.tex`) is the organisation's write-up of this project, not an external paper. It describes a Transformer with quantisation and pruning for the Neural Engine, and reports results on the synthetic data. The code in this repository has no Transformer, quantisation or pruning, and no file records those results, so none of it is repeated here. This is one of the organisation's experimental implementations; published code alone does not establish independent reproduction or production readiness.

## Licence

MIT. See [LICENSE](LICENSE).
