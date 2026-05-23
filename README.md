# Arabic Sign Language Classification 🤟

A deep learning project that classifies **32 Arabic Sign Language (ASL) alphabet 
gestures** using transfer learning. Two CNN architectures are implemented, trained, 
and compared: **EfficientNetB0** and **MobileNetV2**.

---

## Dataset
- **Source:** Arabic Sign Language Dataset (2022) — Kaggle
- **Total images:** 14,202 RGB images
- **Classes:** 32 (one per Arabic letter)
- **Input size:** 224 × 224 pixels

---

## Models

### EfficientNetB0
- ImageNet pretrained, top 50 layers fine-tuned
- Global Average Pooling → Batch Normalization → Dropout (0.3) → Softmax (32)
- **Validation Accuracy: ~90%**

### MobileNetV2
- ImageNet pretrained, upper layers fine-tuned
- Global Average Pooling → Dropout → Softmax (32)
- **Validation Accuracy: ~85%**

| Model | Accuracy | Parameters | Speed |
|-------|----------|------------|-------|
| EfficientNetB0 | ~90% | Higher | Moderate |
| MobileNetV2 | ~85% | Lower | Fast |

---

## Methodology

### Preprocessing & Augmentation
- Resized to 224×224, model-specific preprocessing applied
- Augmentation: random rotation (±15°), width/height shifts, zoom
- No horizontal flip (hand orientation is semantically meaningful)

### Training
- Optimizer: Adam (lr = 1e-4)
- Loss: Categorical Cross-Entropy
- Batch size: 32 | Epochs: up to 30
- Early stopping (patience = 6)
- Stratified 5-Fold Cross-Validation

### Evaluation
- Accuracy, Precision, Recall, F1-score
- Confusion Matrix
- Training/validation loss & accuracy curves

---

## Project Structure
Arabic-Sign-Language-Classification/
├── efficientnet_model.ipynb   # EfficientNetB0 training & evaluation
├── mobilenet_model.ipynb      # MobileNetV2 training & evaluation
├── report.docx                # Full project report
└── README.md

## How to Run
1. Download the dataset from Kaggle:  
   `https://www.kaggle.com/datasets/...`
2. Place images in a `dataset/` folder
3. Open either notebook in Jupyter or Google Colab and run all cells

## Requirements
```bash
pip install tensorflow keras numpy matplotlib scikit-learn
```

## Results Summary
- EfficientNetB0 achieves higher accuracy with strong generalization
- MobileNetV2 trains faster and is better suited for real-time/edge deployment
- Both models show stable convergence with minimal overfitting

## Future Work
- Video-based (temporal) sign language recognition
- Background removal preprocessing
- Edge device deployment (TensorFlow Lite)

## References
- Tan & Le (2019) — EfficientNet
- Sandler et al. (2018) — MobileNetV2
- Kaggle Arabic Sign Language Dataset (2022)
- Goodfellow, Bengio & Courville (2016) — Deep Learning
