# Lung & Colon Cancer Histopathology Image Classification (CNN)

A complete deep-learning assignment notebook that trains a Convolutional Neural Network (CNN) to classify histopathology images of **lung and colon cancer** into 5 classes using the Kaggle **Lung and Colon Cancer Histopathological Images** dataset.

**Open in Colab:**
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MBN4/cancer-cnn-classification/blob/main/cancer_cnn_classification.ipynb)

**Dataset (Kaggle):** [andrewmvd/lung-and-colon-cancer-histopathological-images](https://www.kaggle.com/datasets/andrewmvd/lung-and-colon-cancer-histopathological-images) — 25,000 images, 5 classes (`colon_aca`, `colon_n`, `lung_aca`, `lung_n`, `lung_scc`), downloaded automatically with `kagglehub`.

## Requirements covered

| # | Task | Notebook section |
|---|------|------------------|
| 1 | Exploratory Data Analysis (EDA) | Step 1 — class balance, sample images, image size/format stats, mean RGB per class |
| 2 | CNN model implementation | Step 2 — 4 Conv + BatchNorm + MaxPool blocks, GAP, Dense, Dropout, Softmax |
| 3 | 10 test images with Actual & Predicted labels | Step 3 — 2×5 grid with actual, predicted and confidence |
| 4 | Accuracy and validation | Step 4 — train/validation/test accuracy, loss and error table |
| 5 | Classification report | Step 5 — precision, recall, F1 per class + macro/weighted averages |
| 6 | Confusion matrix | Step 6 — 5×5 confusion matrix plot and table |
| 7 | Training accuracy and loss/error graphs | Step 7 — accuracy and loss curves + history CSV |
| 8 | Ten actual vs predicted cancer records | Step 8 — table with file, actual class, predicted class, confidence, correctness |
| 9 | Model saving and reloading | Step 9 — save `.keras`, reload, verify identical predictions |
| 10 | Visual workflow diagram | Step 10 — pipeline diagram saved as PNG |

**Dataset split:** 70% training / 20% testing / 10% validation (stratified, seed = 42).

## Results (from the executed Colab run on a T4 GPU)

| Metric | Value |
|---|---|
| Training accuracy (last epoch) | 99.20% |
| Best validation accuracy (10% split) | 99.20% |
| Test accuracy (20% split) | **99.60%** |
| Test loss | 0.0109 |
| 10 sample test images | 10 / 10 correct |
| Model save & reload | predictions identical (max prob. difference 0.0) |
| Model size | 3.19 MB |

The executed notebook (with all plots and outputs) is committed as `cancer_cnn_classification.ipynb`.

![Confusion matrix](results/step6_confusion_matrix.png)

![Training accuracy and loss](results/step7_training_accuracy_loss.png)

## How to run

### Google Colab (recommended)
1. Click the **Open in Colab** badge above (or upload `cancer_cnn_classification.ipynb` to [colab.research.google.com](https://colab.research.google.com/)).
2. `Runtime → Change runtime type → T4 GPU` (CPU works too but is slower).
3. `Runtime → Run all`.

### Kaggle Notebooks
1. Create a new Kaggle notebook and upload `cancer_cnn_classification.ipynb` (`File → Import Notebook`).
2. In **Settings**, enable **GPU (T4 ×2 / P100)** and Internet if prompted.
3. `Run All`. The notebook installs/downloads the dataset itself with `kagglehub`.

### Local
```bash
pip install -r requirements.txt
jupyter notebook cancer_cnn_classification.ipynb
```

## Outputs

Running the notebook writes:

- `results/step1_class_distribution.png`
- `results/step1_sample_images.png`
- `results/step1_image_size_distribution.png`
- `results/step1_mean_rgb_per_class.png`
- `results/step3_10_test_predictions.png`
- `results/step4_accuracy_validation.csv`
- `results/classification_report.csv`
- `results/step6_confusion_matrix.png`
- `results/step7_training_accuracy_loss.png`
- `results/training_history.csv`
- `results/step8_ten_actual_vs_predicted_records.csv`
- `results/step9_save_reload_summary.json`
- `results/step10_workflow_diagram.png`
- `models/best_cancer_cnn.keras`
- `models/cancer_cnn_final.keras`
- `models/class_names.json`

## Visual workflow

```mermaid
flowchart TD
    A[1. Kaggle Dataset Download<br/>25,000 images, 5 classes] --> B[2. EDA<br/>Class balance, samples, sizes, RGB]
    B --> C[3. Stratified Split<br/>70% Train / 20% Test / 10% Validation]
    C --> D[4. Preprocessing & Augmentation<br/>Resize 128x128, normalize, flips/brightness]
    D --> E[5. CNN Model<br/>4 Conv+BN+Pool blocks → GAP → Dense → Dropout → Softmax]
    E --> F[6. Training<br/>Adam, sparse cross-entropy, checkpoint/early stopping/LR schedule]
    F --> G[7. Evaluation<br/>Accuracy & validation, classification report, confusion matrix, accuracy/loss graphs]
    G --> H[8. Predictions<br/>10 test images actual vs predicted + 10 cancer records]
    H --> I[9. Save & Reload Model<br/>.keras model reloaded and predictions verified]
    I --> J[10. Visual Workflow Diagram]
```

## Files

- `cancer_cnn_classification.ipynb` — main notebook (Colab & Kaggle compatible)
- `requirements.txt` — Python dependencies
- `results/` — generated plots, reports and CSV/JSON outputs
- `models/` — saved Keras model and class label mapping (created when you run the notebook; not committed)
