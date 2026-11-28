# 🌱 Offline Crop Disease Detector

### Mobile Edge AI | TensorFlow Lite | Streamlit | Plant Disease Classification

An offline-first crop disease screening application that uses a lightweight MobileNetV3Small model to identify possible plant diseases from leaf photographs.

The application runs inference locally using an INT8-quantized TensorFlow Lite model, making it suitable for demonstrations of edge AI in environments with limited internet connectivity.

## ✨ Features

- Plant disease classification across 38 classes.
- MobileNetV3Small image classification architecture.
- TensorFlow Lite INT8 quantization.
- Lightweight model of approximately 1.2 MB.
- Offline image inference.
- Top-3 prediction display.
- English and Telugu interface.
- Basic disease precautions.
- Streamlit interactive interface.
- External dataset evaluation using PlantDoc.

## 🧠 Model Architecture

**Base model:** MobileNetV3Small

**Input size:** 160 × 160 × 3

**Output classes:** 38

**Framework:** TensorFlow / Keras

**Deployment format:** TensorFlow Lite INT8

The original model was trained using PlantVillage images. A separate fine-tuning experiment incorporated compatible PlantDoc training images.

The fine-tuned model was evaluated separately and was not selected for deployment because its INT8 performance was lower.

## 📊 Model Evaluation

### 1. PlantVillage validation

| Metric | Result |
|---|---:|
| Accuracy | 92.24% |
| Macro Precision | 89.63% |
| Macro Recall | 92.63% |
| Macro F1-score | 90.50% |

These results represent the stratified PlantVillage validation split.

### 2. PlantDoc external test evaluation

| Metric | Result |
|---|---:|
| Evaluated images | 137 |
| Mapped classes | 16 |
| Top-1 accuracy | 9.49% |
| Top-3 accuracy | 29.93% |

The PlantDoc evaluation uses a compatible subset of its separate test folder. Some category mappings are approximate, and the sample is relatively small and imbalanced.

The substantial performance difference highlights a domain-generalization problem: a model performing well on laboratory-style images may struggle with images from different environments.

### 3. Fine-tuning experiment

| Model | PlantDoc Top-1 Accuracy |
|---|---:|
| Baseline Keras | 16.06% |
| Fine-tuned Keras | 16.79% |
| Fine-tuned INT8 | 7.30% |

The fine-tuned model did not provide a meaningful improvement. The original INT8 model was retained for the application.

Note: The Keras comparison and original INT8 evaluation were conducted as separate experiments. Do not interpret their scores as directly interchangeable.

## 📱 Application

The Streamlit application supports:

- Leaf image upload.
- Local TensorFlow Lite inference.
- Top-3 predictions.
- English and Telugu text.
- Basic precautionary guidance.
- Prediction uncertainty and limitation warnings.

The model runs locally after installation. Internet access is not required for image inference.

## 🗂️ Project Structure

```text
Crop_Disease_Detector/
│
├── app/
│   └── app.py
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── test/
│
├── models/
│   ├── best_model.keras
│   ├── final_model.keras
│   └── plant_disease_int8.tflite
│
├── notebooks/
│
├── reports/
│   ├── classification_report.csv
│   ├── classification_report.txt
│   ├── confusion_matrix.png
│   ├── metrics.json
│   ├── plantdoc_metrics.json
│   └── plantdoc_predictions.csv
│
├── src/
│   ├── train.py
│   ├── evaluate.py
│   ├── convert_tflite.py
│   ├── evaluate_plantdoc.py
│   ├── finetune.py
│   ├── compare_finetuned.py
│   └── evaluate_finetuned_tflite.py
│
├── requirements.txt
├── README.md
└── .gitignore
```

## ⚙️ Installation

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd Crop_Disease_Detector
```

### 2. Create a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Download model and label artifacts

Ensure the following files are available:

```text
models/plant_disease_int8.tflite
reports/class_names.json
```

Dataset files and large training artifacts may need to be downloaded separately if they are not included in the repository.

### 5. Run the application

```bash
streamlit run app/app.py
```

Open the local URL displayed in the terminal.

## 📚 Datasets

**PlantVillage**

Used for model training and validation.

**PlantDoc**

Used for external evaluation and a separate fine-tuning experiment.

Dataset usage and redistribution should follow the respective dataset licenses and terms.

## ⚠️ Limitations

- Performance on PlantDoc was substantially lower than PlantVillage validation performance.
- The external test subset contains only 137 mapped images across 16 classes.
- Some dataset labels required approximate mapping.
- Model scores are not calibrated probabilities of diagnostic correctness.
- Similar-looking diseases may be confused.
- The application does not identify every possible plant disease.
- Recommendations are general precautions, not treatment prescriptions.

This project is an educational AI screening prototype, not a validated agricultural diagnostic system. Farmers should consult agricultural experts before making treatment decisions.

## 🚀 Future Improvements

- Collect more diverse real-world leaf images.
- Improve domain generalization.
- Investigate quantization-aware training.
- Add unknown-disease detection.
- Improve confidence calibration.
- Develop a native Android application.
- Expand regional language support.
- Collaborate with agricultural experts for field validation.

## 👩‍💻 Technologies Used

- Python
- TensorFlow
- Keras
- TensorFlow Lite
- NumPy
- Scikit-learn
- Pillow
- Streamlit

---

**Built as an Offline-First Mobile Edge AI project.**
