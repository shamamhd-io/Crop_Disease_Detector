import json
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
)

DATA_DIR = Path(
    "data/raw/plantvillage/Plant_leave_diseases_dataset_without_augmentation"
)

MODEL_PATH = Path("models/best_model.keras")
CLASS_NAMES_PATH = Path("reports/class_names.json")

IMAGE_SIZE = 160
BATCH_SIZE = 32
SEED = 42

print("Loading class names...")
with open(CLASS_NAMES_PATH) as file:
    class_names = json.load(file)

print("Number of classes:", len(class_names))

print("\nReconstructing stratified validation split...")
class_to_index = {name: i for i, name in enumerate(class_names)}

image_paths = []
labels = []

valid_extensions = {".jpg", ".jpeg", ".png"}

for class_name in class_names:
    class_folder = DATA_DIR / class_name

    for image_path in class_folder.iterdir():
        if image_path.is_file() and image_path.suffix.lower() in valid_extensions:
            image_paths.append(str(image_path))
            labels.append(class_to_index[class_name])

image_paths = np.array(image_paths)
labels = np.array(labels, dtype=np.int32)

_, X_val, _, y_true = train_test_split(
    image_paths,
    labels,
    test_size=0.2,
    random_state=SEED,
    stratify=labels,
)

print("Validation images:", len(X_val))

print("\nValidation images per class:")
for i, name in enumerate(class_names):
    print(f"{name}: {np.sum(y_true == i)}")


def load_image(path, label):
    image = tf.io.read_file(path)
    image = tf.io.decode_image(
        image,
        channels=3,
        expand_animations=False,
    )
    image.set_shape([None, None, 3])
    image = tf.image.resize(image, (IMAGE_SIZE, IMAGE_SIZE))
    return image, label


val_ds = tf.data.Dataset.from_tensor_slices((X_val, y_true))
val_ds = val_ds.map(
    load_image,
    num_parallel_calls=tf.data.AUTOTUNE,
)
val_ds = val_ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

print("\nLoading best model...")
model = tf.keras.models.load_model(MODEL_PATH)

print("\nGenerating predictions...")
probabilities = model.predict(val_ds, verbose=1)
y_pred = np.argmax(probabilities, axis=1)

print("\n========== MODEL EVALUATION ==========")

accuracy = accuracy_score(y_true, y_pred)
precision = precision_score(
    y_true, y_pred, average="macro", zero_division=0
)
recall = recall_score(
    y_true, y_pred, average="macro", zero_division=0
)
f1 = f1_score(
    y_true, y_pred, average="macro", zero_division=0
)

print(f"Accuracy:        {accuracy:.4f}")
print(f"Macro Precision: {precision:.4f}")
print(f"Macro Recall:    {recall:.4f}")
print(f"Macro F1-score:  {f1:.4f}")

print("\n========== CLASSIFICATION REPORT ==========")

report = classification_report(
    y_true,
    y_pred,
    labels=list(range(len(class_names))),
    target_names=class_names,
    zero_division=0,
)

print(report)

Path("reports").mkdir(exist_ok=True)

with open("reports/classification_report.txt", "w") as file:
    file.write(report)

report_dict = classification_report(
    y_true,
    y_pred,
    labels=list(range(len(class_names))),
    target_names=class_names,
    output_dict=True,
    zero_division=0,
)

pd.DataFrame(report_dict).transpose().to_csv(
    "reports/classification_report.csv"
)

metrics = {
    "accuracy": float(accuracy),
    "macro_precision": float(precision),
    "macro_recall": float(recall),
    "macro_f1": float(f1),
    "number_of_classes": len(class_names),
    "validation_images": len(y_true),
}

with open("reports/metrics.json", "w") as file:
    json.dump(metrics, file, indent=4)

print("\nGenerating confusion matrix...")
cm = confusion_matrix(
    y_true,
    y_pred,
    labels=list(range(len(class_names))),
)

plt.figure(figsize=(22, 18))
sns.heatmap(
    cm,
    cmap="Blues",
    xticklabels=class_names,
    yticklabels=class_names,
)

plt.title("Plant Disease Classification - Confusion Matrix")
plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")
plt.xticks(rotation=90, fontsize=7)
plt.yticks(rotation=0, fontsize=7)
plt.tight_layout()

plt.savefig(
    "reports/confusion_matrix.png",
    dpi=200,
    bbox_inches="tight",
)
plt.close()

print("\nEvaluation completed successfully!")
print("Reports saved in the reports/ folder.")
