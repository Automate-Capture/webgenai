# WebGenAI

WebGenAI trains a small convolutional network to label 128 x 128 pixel patches of a page mockup as header, nav, card or footer, and rebuilds the page's layout regions from those labels.

**Status.** An experimental implementation, run from a source checkout. It does not generate web components or HTML. Its output is a dictionary of four rectangles. It is trained only on synthetic images whose labels come from a brightness heuristic, and no trained model or result file is in the repository.

![A synthetic mockup is labelled by a brightness heuristic, cut into twelve 128 pixel patches, and a small classifier is trained to name each patch. The training label and the classifier output are the same grid for every generated image.](assets/figures/patches-light.svg#only-light)
![A synthetic mockup is labelled by a brightness heuristic, cut into twelve 128 pixel patches, and a small classifier is trained to name each patch. The training label and the classifier output are the same grid for every generated image.](assets/figures/patches-dark.svg#only-dark)

## What it does

1. `DatasetGenerator` draws a 400 x 300 synthetic mockup with a header band, a sidebar band, a footer band and a content area, and labels it with the layout detector copied from [design2web](https://github.com/Automate-Capture/design2web).
2. `ModelTrainer` cuts each image into 128 x 128 patches (12 per image), gives each patch the class of the region that covers most of it, and trains `ComponentClassifier` with Adam and cross-entropy.
3. `ComponentClassifierInference.predict_image_layout` classifies every patch of a new image and returns, for each class, the bounding box of its patches. Every box edge falls on a multiple of 128 pixels.

## What a result means

The generator makes the same layout every time, so all 50 images from `DatasetGenerator(seed=42)` give the same 12 labels. The `header` class never occurs. A classifier that learns this fixed grid scores close to 100% on its validation split whatever it has learned about layouts. In one CPU run (50 images, 10 epochs) validation accuracy reached 1.0 at epoch 6. No real mockup was tested, and no result file is recorded in the repository.

The benchmark module compares the model with the heuristic that produced its labels. Its "ANE" latency is an estimate that assumes a 3.5x speed-up on the measured CPU time, not a measurement on the Apple Neural Engine.

## Install

The repository is not on PyPI. See [Installation](getting-started/installation.md) and the [Quick Start](getting-started/quick-start.md).
