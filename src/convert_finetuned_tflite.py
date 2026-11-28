import json
from pathlib import Path
import numpy as np
import tensorflow as tf

BASE = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE / "models/plantdoc_finetuned.keras"
OUTPUT_PATH = BASE / "models/plantdoc_finetuned_int8.tflite"
PV_DIR = BASE / "data/raw/plantvillage/Plant_leave_diseases_dataset_without_augmentation"

with open(BASE / "reports/class_names.json") as f:
    class_names = json.load(f)

representative_images = []

for class_name in class_names:
    folder = PV_DIR / class_name
    files = sorted([
        p for p in folder.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    ])

    for path in files[:3]:
        image = tf.keras.utils.load_img(
            path, target_size=(160, 160)
        )
        image = tf.keras.utils.img_to_array(image).astype(np.float32)
        representative_images.append(image)

def representative_dataset():
    for image in representative_images:
        yield [np.expand_dims(image, axis=0)]

print("Loading fine-tuned model...")
model = tf.keras.models.load_model(MODEL_PATH)

converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
converter.representative_dataset = representative_dataset
converter.target_spec.supported_ops = [
    tf.lite.OpsSet.TFLITE_BUILTINS_INT8
]
converter.inference_input_type = tf.uint8
converter.inference_output_type = tf.uint8

print("Converting to INT8...")
tflite_model = converter.convert()

OUTPUT_PATH.write_bytes(tflite_model)

print("\nConversion successful!")
print("Model:", OUTPUT_PATH)
print("Size:", round(OUTPUT_PATH.stat().st_size / (1024 * 1024), 2), "MB")
