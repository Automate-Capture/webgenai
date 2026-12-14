# Quick Start

This generates 50 synthetic images and trains for 10 epochs on a CPU. Run it from the root of the checkout (see [Installation](installation.md)).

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

The printed regions are from one run. Every edge is a multiple of 128 pixels, the sidebar and content boxes stop at y = 256 although the sidebar band in the image runs the full height, and there is no header. All of this follows from the fixed label grid described on the [home page](../index.md). Another run may differ in detail.

## Command line

```bash
python -m ane_design_model.dataset_generator --count 50 --output ./dataset --seed 42
python -m ane_design_model.benchmark --model ./model.pt --dataset ./dataset --output ./benchmark_results.json
```

The benchmark writes accuracy against the brightness heuristic (which produced the labels), a latency comparison whose "ANE" figure is the CPU time divided by an assumed 3.5, and the model file size.
