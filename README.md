# Deep Learning-Based Handwritten Character Classification Using EMNIST

A custom Convolutional Neural Network (CNN) trained to classify all 26 handwritten English letters using the EMNIST Letters dataset.

## Results

| Metric | Score |
|---|---|
| Test Accuracy | **89.28%** |
| Weighted F1-Score | **0.90** |
| Training Accuracy | 94.72% |
| Validation Accuracy | 90.33% |

## Dataset

- EMNIST Letters dataset — 145,600 greyscale images (28x28px) of handwritten A-Z
- Loaded via TensorFlow Datasets (TFDS)
- Required custom orientation correction (rotation + horizontal flip) due to raw format

## Model Architecture

Custom Sequential CNN with 112,538 trainable parameters:

- Conv2D (32 filters, 3x3) → MaxPooling2D
- Conv2D (64 filters, 3x3) → MaxPooling2D
- Conv2D (128 filters, 3x3) → MaxPooling2D
- Flatten → Dense (128 units, ReLU)
- Output: Dense (26 units, Softmax)

## Preprocessing

- Orientation correction (rotate + flip raw EMNIST images)
- Pixel normalisation from [0, 255] to [0, 1]
- Reshape to (28, 28, 1) for convolutional input
- Label shifting from 1-26 to 0-25 for Softmax compatibility

## Training

- 15 epochs, monitored via accuracy and loss curves
- Mild overfitting detected after epoch 12
- Evaluation via Classification Report and Confusion Matrix

## Key Findings

- Model performs strongly on structurally distinct letters (M, H)
- Struggles with visually similar characters (I vs L, Q vs G)
- Stochastic weight initialisation causes minor variance across runs

## Tech Stack

- Python, TensorFlow, Keras
- NumPy, Matplotlib
- TensorFlow Datasets (TFDS)

## How to Run

```bash
pip install tensorflow tensorflow-datasets numpy matplotlib
jupyter notebook deeplearning_handwriting.ipynb
```
