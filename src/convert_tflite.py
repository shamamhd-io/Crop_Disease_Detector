import json
from pathlib import Path

import numpy as np
import tensorflow as tf

DATA_DIR = Path(
    "data/raw/plantvillage/Plant_leave_diseases_dataset_without_augmentation"
)

MODEL_PATH = "models/best_model.keras"
OUTPUT_PATH = "models/plant_disease_int8.tflite"

IMAGE_SIZE = 160
SEED = 42
REPRESENTATIVE_SAMPLES = 100

print("Loading trained model...")
model = tf.keras.models.load_model(MODEL_PATH)

print("Model input:", model.input_shape)
print("Model output:", model.output_shape)

print("\nCollecting representative images...")
with open("reports/class_names.json") as file:
    class_names = json.load(file)

image_paths = []

for class_name in class_names:
    folder = DATA_DIR / class_name
    paths = sorted(
        p for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    image_paths.extend(paths)

rng = np.random.default_rng(SEED)
selected = rng.choice(
    image_paths,
    size=min(REPRESENTATIVE_SAMPLES, len(image_paths)),
    replace=False,
)

def representative_dataset():
    for path in selected:
        image = tf.io.read_file(str(path))
        image = tf.io.decode_image(
            image,
            channels=3,
            expand_animations=False,
        )
        image.set_shape([None, None, 3])
        image = tf.image.resize(image, (IMAGE_SIZE, IMAGE_SIZE))
        image = tf.cast(image, tf.float32)
        yield [tf.expand_dims(image, axis=0).numpy()]

print("Representative images:", len(selected))

print("\nConfiguring full INT8 quantization...")
converter = tf.lite.TFLiteConverter.from_keras_model(model)

converter.optimizations = [tf.lite.Optimize.DEFAULT]
converter.representative_dataset = representative_dataset

converter.target_spec.supported_ops = [
    tf.lite.OpsSet.TFLITE_BUILTINS_INT8
]

converter.inference_input_type = tf.uint8
converter.inference_output_type = tf.uint8

print("\nConverting model...")
tflite_model = converter.convert()

Path("models").mkdir(exist_ok=True)

with open(OUTPUT_PATH, "wb") as file:
    file.write(tflite_model)

print("\nTesting converted model...")
interpreter = tf.lite.Interpreter(model_path=OUTPUT_PATH)
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

print("Input details:", input_details)
print("Output details:", output_details)

input_info = {
    "input_shape": input_details[0]["shape"].tolist(),
    "input_dtype": str(input_details[0]["dtype"]),
    "output_shape": output_details[0]["shape"].tolist(),
    "output_dtype": str(output_details[0]["dtype"]),
}

with open("models/tflite_metadata.json", "w") as file:
    json.dump(input_info, file, indent=4)

print("\n========== CONVERSION SUCCESSFUL ==========")
print("Model:", OUTPUT_PATH)
print(f"File size: {Path(OUTPUT_PATH).stat().st_size / (1024 * 1024):.2f} MB")
print("Metadata: models/tflite_metadata.json")
