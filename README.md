```markdown
# Fine-Grained Dog Breed Identification using Deep Transfer Learning

This repository contains a complete, end-to-end Deep Learning pipeline built with **TensorFlow / Keras** to classify images of dogs into **120 unique breeds** using the Kaggle [Dog Breed Identification Dataset](https://www.kaggle.com/c/dog-breed-identification).

To achieve optimal performance on this fine-grained computer vision task, we implemented a progressive development strategy starting from a frozen baseline and scaling up to a state-of-the-art, fine-tuned deep network.

---

## 📊 Progressive Performance Summary

We iteratively built, trained, and evaluated four separate neural network setups. By selecting architectures systematically and applying controlled fine-tuning with low learning rates, validation accuracy was progressively bumped from **~59.77%** up to **84.92%**:

| Model Stage | Architecture Base | Training Paradigm | Max Validation Accuracy |
| :--- | :--- | :--- | :---: |
| **Model 1** | VGG16 | Frozen Feature Extractor (10 Epochs) | **59.77%** |
| **Model 2** | ResNet50 | Frozen Feature Extractor (10 Epochs) | **69.49%** |
| **Model 3** | ResNet50 | Fine-tuning Top 15 Layers ($LR = 10^{-5}$) | **74.76%** |
| **Model 4** | **EfficientNetV2S** | **Fine-tuning Top 30 Layers ($LR = 10^{-5}$)** | **84.92%** |

---

## 📈 Performance Visualizations

### 1. Accuracy Progression
The line chart below tracks the validation accuracy of all four model iterations across training epochs, illustrating the clear performance jump achieved by moving to the EfficientNetV2S architecture:

![Accuracy Progression Line Plot](accuracy_comparison_line.png)

### 2. Best Model Comparison
Our final fine-tuned **EfficientNetV2S** model achieved a peak validation accuracy of **84.92%**, meeting our target performance threshold:

![Best Accuracy Bar Plot](accuracy_comparison_bar.png)

---

## 🔍 Deep Dive: Error & Confusion Analysis

Evaluating the final model using a **$120 \times 120$ Confusion Matrix** highlighted that the classifier is highly robust across almost all breeds, with errors concentrated almost entirely among visually indistinguishable sibling breeds:

* **Poodle Variants (Top Confusion)**: The most frequent misclassifications occur between *Toy Poodles* and *Miniature Poodles*. This is a logical limitation of 2D image scale, as these breeds differ almost exclusively in physical size.
* **Visual Siblings**: Highly similar breed pairs with overlapping coat patterns and facial structures are occasionally confused:
  * *Eskimo Dog* $\leftrightarrow$ *Siberian Husky*
  * *Collie* $\leftrightarrow$ *Border Collie*
  * *Cardigan Welsh Corgi* $\leftrightarrow$ *Pembroke Welsh Corgi*

---

## 🛠️ Tech Stack & Key Libraries
* **Framework**: TensorFlow 2.x / Keras
* **Architectures**: VGG16, ResNet50, EfficientNetV2S
* **Data Pipeline**: `ImageDataGenerator` with targeted preprocessing functions mapping image frames directly from pandas DataFrames
* **Visualization**: Matplotlib, Seaborn
* **Evaluation**: Scikit-Learn (`confusion_matrix`, `classification_report`)

---

## 🚀 Project Pipeline Structure

1. **Data Loading & Prep**: Downloading dataset via Kaggle API, mapping labels to local image file paths.
2. **VGG16 & ResNet50 Baselines**: Freezing weights of pre-trained ImageNet models and training dense classifier heads with Adam optimizer ($LR=10^{-3}$).
3. **ResNet50 Fine-Tuning**: Unfreezing top 15 layers and training with a conservative learning rate ($LR=10^{-5}$) to prevent catastrophic forgetting.
4. **EfficientNetV2S Optimization**: Training an EfficientNet-based classifier and fine-tuning its top 30 layers with early stopping to achieve **84.92%** accuracy.
5. **Evaluation**: Generating prediction vectors, mapping classification mappings, plotting confusion heatmaps, and identifying top breed confusion profiles.
```
