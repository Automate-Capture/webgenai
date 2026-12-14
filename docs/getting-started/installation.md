# Installation

The project is not published on PyPI or npm. Clone it and install the dependencies. The repository is `webgenai`; the Python package is `ane_design_model`.

```bash
git clone https://github.com/Automate-Capture/webgenai.git
cd webgenai
pip install numpy torch pillow
```

Run Python from the checkout, so that `ane_design_model` is importable. Python 3.10 or later is needed.

`pyproject.toml` lists NumPy, PyTorch and Pillow.

An editable install also works (checked with `--no-deps`):

```bash
pip install -e ".[dev]"
```

## Tests

```bash
pip install pytest
pytest tests/
```

## Documentation site

```bash
pip install mkdocs-material
mkdocs build --strict
```
