# 🐦 Bird Object Localization using MobileNetV2

A TensorFlow/Keras implementation of **bird object localization** using **transfer learning** with a pre-trained **MobileNetV2** backbone. The model predicts bounding box coordinates around birds in images from the **Caltech Birds 2010** dataset through bounding box regression.

---

## 🚀 Features

- Transfer Learning with MobileNetV2
- Bounding Box Regression
- TensorFlow/Keras implementation
- Image preprocessing and normalization
- IoU-based localization evaluation
- Bounding box visualization

---

## 📂 Dataset

**Dataset:** Caltech Birds 2010 (CUB-200-2010)

### Preprocessing

- Resized images to **224 × 224**
- Normalized pixel values to **[-1, 1]**
- Normalized bounding box coordinates
- Built efficient TensorFlow data pipelines

---

## 🏗️ Model Architecture

```
Input Image (224 × 224 × 3)
            │
            ▼
Pre-trained MobileNetV2
            │
            ▼
GlobalAveragePooling2D
            │
            ▼
Flatten
            │
            ▼
Dense (1024, ReLU)
            │
            ▼
Dense (512, ReLU)
            │
            ▼
Dense (4, Linear)
            │
            ▼
Bounding Box Coordinates
[xmin, ymin, xmax, ymax]
```

---

## ⚙️ Training Configuration

| Parameter | Value |
|-----------|-------|
| Framework | TensorFlow / Keras |
| Backbone | MobileNetV2 |
| Optimizer | SGD (Momentum = 0.9) |
| Loss Function | Mean Squared Error (MSE) |
| Batch Size | 32 |
| Epochs | 50 |
| Input Size | 224 × 224 × 3 |

---

## 📈 Results

| Metric | Value |
|--------|------:|
| Training Loss | **0.0014** |
| Validation Loss | **0.0149** |
| Localization Success Rate (IoU ≥ 0.5) | **54.6%** |

The model achieved a **validation loss of 0.0149**, with **54.6%** of predicted bounding boxes obtaining an **Intersection over Union (IoU) ≥ 0.5** on the validation set.

---

## 📊 Evaluation

Localization performance is evaluated using **Intersection over Union (IoU)**, which measures the overlap between predicted and ground-truth bounding boxes.

A prediction is considered successful when:

```
IoU ≥ 0.5
```

---

## 🖼️ Sample Predictions

> Add a few prediction results here showing the ground-truth and predicted bounding boxes.

---

## 🛠️ Installation

```bash
git clone https://github.com/<your-username>/bird-object-localization-mobilenetv2.git
cd bird-object-localization-mobilenetv2
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## ▶️ Usage

Run the notebook:

```
Bird_Bounding_Box_Detection.ipynb
```

The notebook performs:

- Data preprocessing
- Model training
- Model evaluation
- IoU calculation
- Bounding box visualization

The trained model is saved as:

```
birds.keras
```

---

## 🧰 Tech Stack

- Python
- TensorFlow
- Keras
- MobileNetV2
- NumPy
- Matplotlib
