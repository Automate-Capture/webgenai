# Architecture

WebGenAI is a small patch classifier for the layout regions of a synthetic mockup. It has no code generation stage. The output of the pipeline is a dictionary of rectangles with the same format as [design2web](https://github.com/Automate-Capture/design2web)'s `detect_layout_regions`.

## Module relationships

```mermaid
graph TD
    A[DatasetGenerator] -->|images + labels.json| B(ModelTrainer)
    B -->|model.pt| E[ComponentClassifierInference]
    M[ComponentClassifier] --> B
    M --> E
    E --> D[ml_detect_layout_regions]
    D --> F[Benchmark]
    H[sources/38c98b3d layout_detector] -->|labels| A
    H --> F
```

## Modules

| Module | Role |
| :--- | :--- |
| `ane_design_model/__init__.py` | Constants (`COMPONENT_CLASSES`, `PATCH_SIZE`, training defaults), type aliases, `get_component_class` and `get_region_name`. |
| `ane_design_model/model.py` | `ComponentClassifier`: two convolution layers and two linear layers, input `(batch, 3, 128, 128)`, 4 output logits. |
| `ane_design_model/dataset_generator.py` | `DatasetGenerator`: draws 400 x 300 synthetic mockups and labels them with the copy of design2web's detector. |
| `ane_design_model/model_trainer.py` | `ModelTrainer`: cuts images into 128 x 128 patches, trains with Adam and cross-entropy, saves the weights. |
| `ane_design_model/inference.py` | `ComponentClassifierInference`: loads the weights, classifies patches, builds region boxes. Calls `ane_forward_pass` from the separate ane-trainer package if it is installed on Apple Silicon, otherwise PyTorch on the CPU. The ane-trainer path is untested. |
| `ane_design_model/ml_layout_detector.py` | `ml_detect_layout_regions`: same signature and result as design2web's detector, using the model. |
| `ane_design_model/benchmark.py` | Compares the model with the heuristic that produced its labels, and times inference. |
| `sources/38c98b3d/` | Copies of design2web's `layout_detector.py` and `types.py`. |
| `tests/` | pytest tests. |

## Data flow

1. **Data.** `DatasetGenerator.generate_dataset` writes `images/img_NNN.png` and `labels.json`. The generator makes the same layout in every image, so every image has the same 12 patch labels.
2. **Training.** `ModelTrainer.train` splits the patches 80/20 at random into training and validation sets, trains, and returns `train_loss`, `val_accuracy` and `epochs_trained`.
3. **Inference.** `predict_image_layout` classifies each patch of an image and returns, for each class, the bounding box of its patches. Box edges are multiples of 128 pixels.
