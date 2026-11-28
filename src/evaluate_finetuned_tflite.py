import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image

BASE = Path(__file__).resolve().parent.parent
TEST_DIR = BASE / "data/raw/plantdoc/PlantDoc-Dataset-master/test"
MODEL_PATH = BASE / "models/plantdoc_finetuned_int8.tflite"

with open(BASE / "reports/class_names.json") as f:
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

for folder, label_name in CLASS_MAPPING.items():
    folder_path = TEST_DIR / folder

    if not folder_path.exists() or label_name not in class_to_index:
        continue

    for path in sorted(folder_path.iterdir()):
        if path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue

        try:
            image = Image.open(path).convert("RGB").resize((160, 160))
            images.append(np.asarray(image, dtype=np.float32))
            labels.append(class_to_index[label_name])
        except Exception as e:
            print("Skipped:", path.name, e)

X = np.asarray(images, dtype=np.float32)
y = np.asarray(labels)

print("Test images:", len(X))

interpreter = tf.lite.Interpreter(
    model_path=str(MODEL_PATH),
    experimental_op_resolver_type=(
        tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES
    ),
)

interpreter.allocate_tensors()

input_details = interpreter.get_input_details()[0]
output_details = interpreter.get_output_details()[0]

input_scale, input_zero = input_details["quantization"]
output_scale, output_zero = output_details["quantization"]

print("Input:", input_details["dtype"], input_details["shape"])
print("Output:", output_details["dtype"], output_details["shape"])

predictions = []
top3_predictions = []

for image in X:
    input_data = np.expand_dims(image, axis=0)

    if input_scale > 0:
        input_data = np.round(input_data / input_scale + input_zero)

    input_data = np.clip(
        input_data,
        np.iinfo(input_details["dtype"]).min,
        np.iinfo(input_details["dtype"]).max,
    ).astype(input_details["dtype"])

    interpreter.set_tensor(input_details["index"], input_data)
    interpreter.invoke()

    output = interpreter.get_tensor(output_details["index"])[0].astype(np.float32)

    if output_scale > 0:
        output = (output - output_zero) * output_scale

    predictions.append(int(np.argmax(output)))
    top3_predictions.append(np.argsort(output)[-3:])

predictions = np.asarray(predictions)

top1 = float(np.mean(predictions == y))
top3 = float(np.mean([
    y[i] in top3_predictions[i] for i in range(len(y))
]))

print("\n========== FINETUNED INT8 RESULTS ==========")
print(f"Top-1 accuracy: {top1 * 100:.2f}%")
print(f"Top-3 accuracy: {top3 * 100:.2f}%")
print(f"Correct: {np.sum(predictions == y)}/{len(y)}")

print("\n========== MODEL COMPARISON ==========")
print("Baseline Keras:       16.06% top-1")
print("Fine-tuned Keras:     16.79% top-1")
print(f"Fine-tuned INT8:      {top1 * 100:.2f}% top-1")

report = {
    "model": "plantdoc_finetuned_int8",
    "images": len(y),
    "top1_accuracy": top1,
    "top3_accuracy": top3,
    "correct": int(np.sum(predictions == y)),
}

output_path = BASE / "reports/finetuned_int8_metrics.json"
with open(output_path, "w") as f:
    json.dump(report, f, indent=4)

print("\nSaved:", output_path)
