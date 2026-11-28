import json
import csv
from pathlib import Path
from collections import defaultdict

import numpy as np
import tensorflow as tf
from PIL import Image


# Step 1: Paths
BASE = Path(__file__).resolve().parent.parent
TEST_DIR = BASE / "data/raw/plantdoc/PlantDoc-Dataset-master/test"
MODEL_PATH = BASE / "models/plant_disease_int8.tflite"
LABEL_PATH = BASE / "reports/class_names.json"
REPORT_DIR = BASE / "reports"

IMAGE_SIZE = (160, 160)


# Step 2: PlantDoc to PlantVillage label mapping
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


# Step 3: Load labels
with open(LABEL_PATH) as f:
    class_names = json.load(f)

class_to_index = {name: i for i, name in enumerate(class_names)}


# Step 4: Load TFLite model
interpreter = tf.lite.Interpreter(
    model_path=str(MODEL_PATH),
    experimental_op_resolver_type=(
        tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES
    ),
)

interpreter.allocate_tensors()

input_detail = interpreter.get_input_details()[0]
output_detail = interpreter.get_output_details()[0]


# Step 5: Image preprocessing
def preprocess(path):
    image = Image.open(path).convert("RGB")
    image = image.resize(IMAGE_SIZE)

    array = np.asarray(image, dtype=np.float32)

    scale, zero_point = input_detail["quantization"]

    if scale > 0:
        array = np.round(array / scale + zero_point)

    dtype = input_detail["dtype"]

    if dtype == np.uint8:
        array = np.clip(array, 0, 255).astype(np.uint8)
    elif dtype == np.int8:
        array = np.clip(array, -128, 127).astype(np.int8)
    else:
        array = array.astype(dtype)

    return np.expand_dims(array, axis=0)


# Step 6: Prediction
def predict(path):
    image = preprocess(path)

    interpreter.set_tensor(input_detail["index"], image)
    interpreter.invoke()

    output = interpreter.get_tensor(output_detail["index"])[0]

    scale, zero_point = output_detail["quantization"]

    if scale > 0:
        output = (output.astype(np.float32) - zero_point) * scale
    else:
        output = output.astype(np.float32)

    top_indices = np.argsort(output)[::-1][:3]

    return output, top_indices


# Step 7: Validate available classes
valid_classes = {}

for folder, model_label in CLASS_MAPPING.items():
    folder_path = TEST_DIR / folder

    if folder_path.is_dir() and model_label in class_to_index:
        valid_classes[folder] = {
            "path": folder_path,
            "label": model_label,
            "index": class_to_index[model_label],
        }

if not valid_classes:
    raise RuntimeError("No matching PlantDoc classes found.")


# Step 8: Evaluate images
results = []
class_metrics = defaultdict(lambda: {
    "total": 0,
    "correct": 0,
    "top3_correct": 0,
})

print("\nStarting PlantDoc external evaluation...")
print("Compatible classes:", len(valid_classes))

for folder, details in valid_classes.items():

    images = sorted(
        p for p in details["path"].iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )

    true_index = details["index"]

    for path in images:
        try:
            output, top_indices = predict(path)

            predicted_index = int(top_indices[0])
            correct = predicted_index == true_index
            top3_correct = true_index in top_indices

            results.append({
                "image": path.name,
                "plantdoc_class": folder,
                "true_label": details["label"],
                "predicted_label": class_names[predicted_index],
                "confidence": float(output[predicted_index]),
                "correct": bool(correct),
                "top3_correct": bool(top3_correct),
            })

            metrics = class_metrics[folder]
            metrics["total"] += 1
            metrics["correct"] += int(correct)
            metrics["top3_correct"] += int(top3_correct)

        except Exception as error:
            print("Image error:", path.name, error)


# Step 9: Calculate metrics
total = len(results)

if total == 0:
    raise RuntimeError("No images were successfully evaluated.")

correct_total = sum(r["correct"] for r in results)
top3_total = sum(r["top3_correct"] for r in results)

accuracy = correct_total / total
top3_accuracy = top3_total / total

print("\n" + "=" * 55)
print("PLANTDOC EXTERNAL EVALUATION RESULTS")
print("=" * 55)

print("Images evaluated:", total)
print("Classes evaluated:", len(class_metrics))
print(f"Top-1 accuracy: {accuracy * 100:.2f}%")
print(f"Top-3 accuracy: {top3_accuracy * 100:.2f}%")

print("\nPER-CLASS RESULTS")
print("-" * 55)

for folder, values in class_metrics.items():
    class_accuracy = values["correct"] / values["total"]
    class_top3 = values["top3_correct"] / values["total"]

    print(
        f"{folder}: {values['correct']}/{values['total']} "
        f"({class_accuracy * 100:.2f}%) | "
        f"Top-3: {class_top3 * 100:.2f}%"
    )


# Step 10: Save reports
REPORT_DIR.mkdir(exist_ok=True)

with open(REPORT_DIR / "plantdoc_predictions.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=results[0].keys())
    writer.writeheader()
    writer.writerows(results)

report = {
    "dataset": "PlantDoc",
    "evaluated_images": total,
    "evaluated_classes": len(class_metrics),
    "top1_accuracy": accuracy,
    "top3_accuracy": top3_accuracy,
    "class_results": {
        name: {
            "total": values["total"],
            "correct": values["correct"],
            "accuracy": values["correct"] / values["total"],
            "top3_accuracy": values["top3_correct"] / values["total"],
        }
        for name, values in class_metrics.items()
    },
}

with open(REPORT_DIR / "plantdoc_metrics.json", "w") as f:
    json.dump(report, f, indent=4)

with open(REPORT_DIR / "plantdoc_report.txt", "w") as f:
    f.write("PLANTDOC EXTERNAL EVALUATION\n")
    f.write(f"Images evaluated: {total}\n")
    f.write(f"Classes evaluated: {len(class_metrics)}\n")
    f.write(f"Top-1 accuracy: {accuracy * 100:.2f}%\n")
    f.write(f"Top-3 accuracy: {top3_accuracy * 100:.2f}%\n")

print("\nEvaluation completed!")
print("Reports saved in:", REPORT_DIR)
