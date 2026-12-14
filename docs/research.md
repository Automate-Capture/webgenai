# Research Background

WebGenAI asks one narrow question: can a small learned patch classifier replace the fixed brightness rules in [design2web](https://github.com/Automate-Capture/design2web) for finding the header, sidebar, content area and footer of a mockup?

## What the code does

- `DatasetGenerator` draws 400 x 300 synthetic mockups and labels them with a copy of design2web's brightness-based detector (`sources/38c98b3d/layout_detector.py`). That output is the "ground truth".
- `ModelTrainer` trains `ComponentClassifier`, a convolutional network with two convolution layers and two linear layers, to name each 128 x 128 patch as header, nav, card or footer.
- `ml_detect_layout_regions` rebuilds design2web's region dictionary from the patch labels.

## What was measured

In one CPU run (50 images, 10 epochs) validation accuracy reached 1.0 at epoch 6. The result is not recorded in the repository. The generator makes the same layout in every image, so all images have the same 12 patch labels, and the `header` class never occurs. A classifier that reproduces this fixed grid scores near 100% regardless of what it has learned about layouts. The model is not evidence of layout detection on a real mockup.

The benchmark compares the model with the heuristic that produced its labels; it reports the heuristic's accuracy as 1.0. Its "ANE" latency is an estimate (CPU time divided by 3.5), not a measurement.

## What was not built or measured

- No generation of web components, HTML, CSS or JavaScript. The output is four rectangles.
- No Transformer, quantisation or pruning, and no composite performance-aware loss.
- No real mockups, screenshots or Figma exports were tested, and no comparison with other design-to-code tools was made.
- Nothing was run on the Apple Neural Engine. `inference.py` can call `ane_forward_pass` from the separate ane-trainer package, a path that is untested.

An earlier version of this page and of the paper reported "70% structural accuracy" and "12 ms latency". No file in the repository records either number, and the code has no structural-accuracy metric. Both were removed.

## References

None. The earlier reference list could not be matched to published works and was removed.
