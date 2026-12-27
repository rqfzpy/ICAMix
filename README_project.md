## Requirements

Tested with Python 3.10, PyTorch 2.3.1, and torchvision 0.18.1.

## Installation

From the project directory, install the dependencies.

```bash
pip install -r requirements.txt
```

## Usage

### Training

```bash
python train_classifier.py --dataset IDRID --model resnet18
```

### Testing

```bash
python test.py --dataset IDRID --model_path trained_model.pt
```
