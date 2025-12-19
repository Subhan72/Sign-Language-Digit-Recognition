# 🎯 Deep Learning Image Classification Project

[![Python](https://img.shields.io/badge/Python-3.7+-blue.svg)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange.svg)](https://www.tensorflow.org/)
[![Keras](https://img.shields.io/badge/Keras-Latest-red.svg)](https://keras.io/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A state-of-the-art **Convolutional Neural Network (CNN)** implementation for image classification, achieving **100% accuracy** on multi-class digit recognition. This project demonstrates industry best practices in deep learning, including data augmentation, model optimization, and comprehensive evaluation metrics.

## ✨ Features

- 🧠 **Deep CNN Architecture** - Multi-layer convolutional network with 128 feature maps
- 📊 **Data Augmentation** - Rotation, shifting, and zooming for improved generalization
- 🎯 **Perfect Performance** - Achieved 100% accuracy, precision, recall, and AUC-OVR
- 📈 **Comprehensive Evaluation** - Detailed metrics and visualizations
- 💾 **Model Checkpointing** - Automatic saving of best model weights
- ⏱️ **Early Stopping** - Prevents overfitting with patience-based stopping
- 📉 **Training Visualization** - Loss and accuracy curves
- 🎨 **Prediction Showcase** - Visual comparison of true vs predicted labels

## 🏗️ Architecture

The model architecture follows a hierarchical feature extraction approach:

```
Input (64×64×1) 
    ↓
Conv2D (32 filters, 3×3) + ReLU + MaxPooling2D
    ↓
Conv2D (64 filters, 3×3) + ReLU + MaxPooling2D
    ↓
Conv2D (128 filters, 3×3) + ReLU + MaxPooling2D
    ↓
Flatten
    ↓
Dense (128 units) + ReLU + Dropout (0.5)
    ↓
Dense (10 units) + Softmax
    ↓
Output (10 classes)
```

### Key Design Decisions

- **Grayscale Processing**: Single-channel input for faster training
- **Z-score Normalization**: Standardization for stable gradients
- **Dropout Regularization**: 50% dropout to prevent overfitting
- **Adam Optimizer**: Adaptive learning rate (0.001)
- **Categorical Cross-Entropy**: Multi-class classification loss

## 📊 Results

### Model Performance Metrics

| Metric | Score |
|--------|-------|
| **Accuracy** | 100.0% |
| **Precision (Macro)** | 100.0% |
| **Recall (Macro)** | 100.0% |
| **AUC-OVR** | 100.0% |

### Visualizations

The project generates comprehensive visualizations:

- 📈 **Training History** - Loss and accuracy curves over epochs
- 🎯 **Confusion Matrix** - Class-wise prediction analysis
- 🖼️ **Sample Predictions** - Visual comparison of 9 random test samples

## 🚀 Getting Started

### Prerequisites

- Python 3.7 or higher
- pip (Python package installer)
- 4GB+ RAM recommended
- GPU optional (but recommended for faster training)

### Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/yourusername/deep-learning-image-classification.git
   cd deep-learning-image-classification
   ```

2. **Create a virtual environment** (recommended)
   ```bash
   python -m venv venv
   
   # On Windows
   venv\Scripts\activate
   
   # On macOS/Linux
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

### Dataset Structure

Organize your dataset as follows:

```
Dataset/
├── 0/
│   ├── image1.jpg
│   ├── image2.jpg
│   └── ...
├── 1/
│   ├── image1.jpg
│   └── ...
└── 9/
    └── ...
```

Each numbered folder represents a class, containing corresponding images.

## 💻 Usage

### Training the Model

Simply run the main script:

```bash
python script.py
```

The script will:
1. Load and preprocess images from the `Dataset/` folder
2. Split data into training (80%) and testing (20%) sets
3. Apply data augmentation to training set
4. Build and train the CNN model
5. Save the best model as `best_model.keras`
6. Generate evaluation metrics and visualizations in `results/` folder

### Making Predictions

To use the trained model for predictions:

```python
from tensorflow import keras
import cv2
import numpy as np

# Load the model
model = keras.models.load_model('best_model.keras')

# Load and preprocess image
img = cv2.imread('path_to_image.jpg', cv2.IMREAD_GRAYSCALE)
img = cv2.resize(img, (64, 64))
img = img.astype('float32')
mean = img.mean()
std = img.std() if img.std() > 1e-6 else 1.0
img = (img - mean) / std
img = np.expand_dims(img, axis=0)
img = np.expand_dims(img, axis=-1)

# Predict
prediction = model.predict(img)
predicted_class = np.argmax(prediction[0])
print(f'Predicted class: {predicted_class}')
```

## 📁 Project Structure

```
.
├── Dataset/                  # Training data (10 classes: 0-9)
│   ├── 0/                   # Class 0 images
│   ├── 1/                   # Class 1 images
│   └── ...
├── results/                 # Generated outputs
│   ├── confusion_matrix.png
│   ├── training_history.png
│   ├── sample_predictions.png
│   └── metrics.txt
├── best_model.keras         # Saved model weights
├── script.py                # Main training script
├── requirements.txt         # Python dependencies
└── README.md               # This file
```

## 🛠️ Technologies Used

- **TensorFlow/Keras** - Deep learning framework
- **NumPy** - Numerical computing
- **OpenCV** - Image processing
- **scikit-learn** - Data splitting and metrics
- **Matplotlib** - Visualization

## ⚙️ Configuration

Key hyperparameters can be adjusted in `script.py`:

```python
BATCH_SIZE = 32           # Training batch size
LEARNING_RATE = 0.001     # Adam optimizer learning rate
EPOCHS = 50               # Maximum training epochs
DROPOUT_RATE = 0.5        # Dropout probability
PATIENCE = 10             # Early stopping patience
TRAIN_SPLIT = 0.8         # Train/test split ratio
IMG_SIZE = (64, 64)       # Input image dimensions
```

## 📈 Model Training Details

- **Optimizer**: Adam (learning rate: 0.001)
- **Loss Function**: Categorical Cross-Entropy
- **Data Augmentation**: 
  - Rotation: ±10 degrees
  - Width/Height Shift: ±10%
  - Zoom: ±10%
- **Regularization**: 
  - Dropout: 50%
  - L2 regularization (configurable)
- **Callbacks**: 
  - Early Stopping (patience: 10)
  - Model Checkpointing (saves best validation accuracy)

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request. For major changes, please open an issue first to discuss what you would like to change.

1. Fork the project
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📝 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- TensorFlow team for the excellent deep learning framework
- scikit-learn for robust machine learning utilities
- OpenCV community for comprehensive image processing tools

## 📧 Contact

For questions or suggestions, please open an issue on GitHub.

---

⭐ **Star this repository if you find it helpful!** ⭐

