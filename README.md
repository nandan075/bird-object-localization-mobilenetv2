# Bird Bounding Box Detector

An end-to-end computer vision and object localization project that predicts coordinates of bounding boxes around birds in images using transfer learning with **MobileNetV2**.

---

## 📊 Dataset
This project uses the **Caltech Birds - 2010** dataset containing images of various bird species with annotated bounding box coordinates.

The preprocessing pipeline performs the following steps:
1. Normalizes the image pixel values between `[-1, 1]`.
2. Resizes all input images to a uniform shape of `(224, 224, 3)`.
3. Normalizes bounding box coordinates `(xmin, ymin, xmax, ymax)` relative to image sizes.

---

## 🧠 Model Architecture

The architecture uses transfer learning to leverage deep representations from a pre-trained feature extractor:

```
          Input Image (224 × 224 × 3)
                      │
                      ▼
        MobileNetV2 (Pre-trained Backbone)
                      │
                      ▼
            GlobalAveragePooling2D
                      │
                      ▼
                   Flatten
                      │
                      ▼
               Dense(1024, ReLU)
                      │
                      ▼
               Dense(512, ReLU)
                      │
                      ▼
          Dense(4, Linear Activation)
                      │
                      ▼
        Output Coordinates: [xmin, ymin, xmax, ymax]
```

### Configuration:
* **Optimizer**: Stochastic Gradient Descent (SGD) with a momentum of `0.9`
* **Loss Function**: Mean Squared Error (MSE)
* **Epochs**: 50
* **Batch Size**: 32

---

## 📈 Performance & Evaluation

* **Loss Trend**: Smooth convergence reaching a validation loss of `~0.014`.
* **Intersection-over-Union (IoU)**: Validated against ground-truth boxes where predictions scoring `IoU >= 0.5` are marked as correct detections.

---

## 🛠️ How to Run
1. Open the **`Bird_Bounding_Box_Detection.ipynb`** notebook in Google Colab or a local Jupyter environment.
2. Select a GPU runtime.
3. Run the installation cell to download dependencies.
4. Run all cells sequentially. The final trained model will save as `birds.keras`.
