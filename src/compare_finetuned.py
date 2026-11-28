import json
import csv
from pathlib import Path

import numpy as np
from PIL import Image
import tensorflow as tf

BASE = Path(__file__).resolve().parent.parent
TEST_DIR = BASE / "data/raw/plantdoc/PlantDoc-Dataset-master/test"
CLASS_FILE = BASE / "reports/class_names.json"

with open(CLASS_FILE) as f:
    class_names = json.load(f)

class_to_index = {name: i for i, name in enumerate(class_names)}

CLASS_MAPPING = {
    "Apple Scab Leaf": "Apple___Apple_scab",
    "Apple rust leaf": "Apple___Cedar_apple_rust",
    "Corn Gray leaf spot": "Corn___Cercospora_leaf_spot Gray_leaf_spot",
    "Corn leaf blight": "Corn___Northern_Leaf_Blight",
    "Corn rust leaf": "Corn___Common_rust",
    "Potato leaf early blight": "Potato___Early_blight",
    "Potato leaf late blight": "Potato___Late_blight",
    "Squash Powdery mildew leaf": "Squash___Powdery_mildew",
    "Tomato Early blight leaf": "Tomato___Early_blight",
    "Tomato Septoria leaf spot": "Tomato___Septoria_leaf_spot",
    "Tomato leaf bacterial spot": "Tomato___Bacterial_spot",
    "Tomato leaf late blight": "Tomato___Late_blight",
    "Tomato leaf mosaic virus": "Tomato___Tomato_mosaic_virus",
    "Tomato leaf yellow virus": "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato mold leaf": "Tomato___Leaf_Mold",
    "grape leaf black rot": "Grape___Black_rot",
}

images = []
labels = []
folder_names = []
image_paths = []

for folder, label_name in CLASS_MAPPING.items():
    folder_path = TEST_DIR / folder

    if not folder_path.exists():
        print("Missing folder:", folder)
        continue

    if label_name not in class_to_index:
        print("Missing model class:", label_name)
        continue

    for path in sorted(folder_path.iterdir()):
        if path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue

        try:
            image = Image.open(path).convert("RGB").resize((160, 160))
            images.append(np.asarray(image, dtype=np.float32))
            labels.append(class_to_index[label_name])
            folder_names.append(folder)
            image_paths.append(str(path))
        except Exception as e:
            print("Skipped:", path.name, e)

X = np.asarray(images, dtype=np.float32)
y = np.asarray(labels)

print("\nPlantDoc test images:", len(X))
print("Mapped classes:", len(set(folder_names)))

models = {
    "Baseline": BASE / "models/best_model.keras",
    "Fine-tuned": BASE / "models/plantdoc_finetuned.keras",
}

results = {}

for model_name, model_path in models.items():
    print(f"\nEvaluating {model_name}...")

    model = tf.keras.models.load_model(model_path)
    probabilities = model.predict(X, batch_size=32, verbose=0)

    predictions = np.argmax(probabilities, axis=1)
    top3 = np.argsort(probabilities, axis=1)[:, -3:]

    accuracy = float(np.mean(predictions == y))
    top3_accuracy = float(np.mean([
        y[i] in top3[i] for i in range(len(y))
    ]))

    results[model_name] = {
        "accuracy": accuracy,
        "top3_accuracy": top3_accuracy,
        "correct": int(np.sum(predictions == y)),
        "total": len(y),
    }

    print(f"Top-1 accuracy: {accuracy * 100:.2f}%")
    print(f"Top-3 accuracy: {top3_accuracy * 100:.2f}%")
    print(f"Correct: {np.sum(predictions == y)}/{len(y)}")

    del model

print("\n========== FINAL COMPARISON ==========")

for name, result in results.items():
    print(
        f"{name:12s} | "
        f"Top-1: {result['accuracy'] * 100:.2f}% | "
        f"Top-3: {result['top3_accuracy'] * 100:.2f}%"
    )

improvement = (
    results["Fine-tuned"]["accuracy"]
    - results["Baseline"]["accuracy"]
) * 100

print(f"\nTop-1 improvement: {improvement:+.2f} percentage points")

report_path = BASE / "reports/finetuned_comparison.json"

with open(report_path, "w") as f:
    json.dump(results, f, indent=4)

print("\nSaved:", report_path)
