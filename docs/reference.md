# API Reference

The Python package is `ane_design_model`. Run Python from the checkout (see [Installation](getting-started/installation.md)).

| Name | What it is |
|---|---|
| `ane_design_model.model.ComponentClassifier` | `nn.Module`. Input `(batch, 3, 128, 128)` float32 in [0, 1]; output `(batch, 4)` logits for header, nav, card, footer |
| `ane_design_model.model.create_model()` | Returns a new `ComponentClassifier` |
| `ane_design_model.dataset_generator.DatasetGenerator(seed=42)` | `generate_synthetic_image(index)` returns a `(300, 400, 3)` uint8 array; `generate_dataset(count, output_dir)` writes `images/img_NNN.png` and `labels.json` and returns the labels |
| `ane_design_model.model_trainer.ModelTrainer(batch_size=16, epochs=10, learning_rate=0.001, device=None)` | `train(dataset_dir, output_path, verbose=True)` saves the weights and returns `train_loss`, `val_accuracy`, `epochs_trained` |
| `ane_design_model.inference.ComponentClassifierInference(model_path, device=None)` | `predict_patch_class(patch)` returns a class id for a `(128, 128, 3)` uint8 patch; `predict_batch(patches)` takes a `(batch, 3, 128, 128)` float tensor; `predict_image_layout(image)` takes a `(H, W, 3)` uint8 image and returns a region dictionary |
| `ane_design_model.ml_layout_detector.ml_detect_layout_regions(image, model_path="./model.pt")` | Same signature and result as design2web's `detect_layout_regions`, using the model |
| `ane_design_model.benchmark` | `benchmark_accuracy(dataset_dir, model_path)`, `benchmark_latency(dataset_dir, model_path, num_samples=10)`; CLI flags `--model`, `--dataset`, `--output` |
| `ane_design_model.COMPONENT_CLASSES`, `get_component_class(name)`, `get_region_name(id)` | `{"header": 0, "nav": 1, "card": 2, "footer": 3}` and lookups (`"sidebar"` and `"content"` are accepted as names) |

## Region format

`predict_image_layout` and `ml_detect_layout_regions` return a dictionary with the keys `header`, `sidebar`, `content` and `footer`. Each value is `None` or `{"x": int, "y": int, "width": int, "height": int}`. Edges are multiples of 128 pixels because the model labels whole patches.

## Notes

- There is no `InferenceEngine`, `LayoutDetector`, `Model`, `evaluate_model`, `generate_synthetic_data` or `load_dataset` in the package.
- The model is trained on synthetic images only. See the [home page](index.md) for what its accuracy figure does and does not show.
- The benchmark's "ANE" latency is the measured CPU time divided by an assumed 3.5, not a measurement on the Neural Engine.
