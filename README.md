## ICAMix

ICAMix is a data augmentation method designed for image classification tasks. It mixes image amplitudes within each class.

The `icamix` Python package is available on PyPI.

[ICAMix on PyPI](https://pypi.org/project/icamix/)

## Installation

You can install `icamix` via pip:

```bash
pip install icamix
```

## Usage

To apply ICAMix in your project:

```python
import icamix

mixed_image = icamix.mix(x, y, num_class, lamb)
```

- `x`: A batch of input images.
- `y`: The corresponding class labels.
- `num_class`: Number of classes in the classification task.
- `lamb`: Mixing ratio.

## Applications Beyond Image Classification

In addition to image classification, ICAMix can be extended to other domains to evaluate its effectiveness. It is particularly relevant for tasks involving frequency-sensitive data, such as biological signals (EEG, fMRI) and data augmentation in natural language processing.
