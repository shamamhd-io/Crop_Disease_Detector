import json
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

BASE = Path(__file__).resolve().parent.parent
PV_DIR = BASE / "data/raw/plantvillage/Plant_leave_diseases_dataset_without_augmentation"
PD_DIR = BASE / "data/raw/plantdoc/PlantDoc-Dataset-master/train"
MODEL_PATH = BASE / "models/best_model.keras"
OUTPUT_PATH = BASE / "models/plantdoc_finetuned.keras"
REPORT_DIR = BASE / "reports"

IMAGE_SIZE = 160
BATCH_SIZE = 32
EPOCHS = 5
SEED = 42
PV_PER_CLASS = 150
PV_VAL_PER_CLASS = 30

tf.keras.utils.set_random_seed(SEED)
rng = np.random.default_rng(SEED)

with open(REPORT_DIR / "class_names.json") as f:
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

EXTENSIONS = {".jpg", ".jpeg", ".png"}

print("\n========== DOMAIN ADAPTATION ==========")
print("PlantVillage + PlantDoc")
print("Loading image paths...")

# Recreate the original PlantVillage split to avoid validation leakage.
pv_paths = []
pv_labels = []

for class_name in class_names:
    folder = PV_DIR / class_name
    paths = [
        str(p) for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in EXTENSIONS
    ]
    pv_paths.extend(paths)
    pv_labels.extend([class_to_index[class_name]] * len(paths))

pv_train, pv_val, y_pv_train, y_pv_val = train_test_split(
    np.array(pv_paths),
    np.array(pv_labels),
    test_size=0.2,
    random_state=SEED,
    stratify=pv_labels,
)

train_paths = []
train_labels = []
val_paths = []
val_labels = []

# Balanced PlantVillage sample for faster fine-tuning.
for class_index, class_name in enumerate(class_names):
    class_train = [
        p for p, y in zip(pv_train, y_pv_train)
        if y == class_index
    ]
    class_val = [
        p for p, y in zip(pv_val, y_pv_val)
        if y == class_index
    ]

    chosen_train = rng.choice(
        class_train,
        size=min(PV_PER_CLASS, len(class_train)),
        replace=False,
    )
    chosen_val = rng.choice(
        class_val,
        size=min(PV_VAL_PER_CLASS, len(class_val)),
        replace=False,
    )

    train_paths.extend(chosen_train.tolist())
    train_labels.extend([class_index] * len(chosen_train))

    val_paths.extend(chosen_val.tolist())
    val_labels.extend([class_index] * len(chosen_val))

print("PlantVillage training sample:", len(train_paths))
print("PlantVillage validation sample:", len(val_paths))

# Add mapped PlantDoc training images.
plantdoc_train_count = 0
plantdoc_val_count = 0

for folder_name, model_label in CLASS_MAPPING.items():
    folder = PD_DIR / folder_name

    if not folder.is_dir() or model_label not in class_to_index:
        print("Skipping missing mapping:", folder_name)
        continue

    paths = sorted(
        str(p) for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in EXTENSIONS
    )

    if len(paths) < 3:
        print("Skipping category with too few images:", folder_name)
        continue

    labels = [class_to_index[model_label]] * len(paths)

    pd_train, pd_val, pd_y_train, pd_y_val = train_test_split(
        paths,
        labels,
        test_size=0.15,
        random_state=SEED,
    )

    train_paths.extend(pd_train)
    train_labels.extend(pd_y_train)
    val_paths.extend(pd_val)
    val_labels.extend(pd_y_val)

    plantdoc_train_count += len(pd_train)
    plantdoc_val_count += len(pd_val)

print("PlantDoc training images:", plantdoc_train_count)
print("PlantDoc validation images:", plantdoc_val_count)

train_paths = np.array(train_paths)
train_labels = np.array(train_labels, dtype=np.int32)
val_paths = np.array(val_paths)
val_labels = np.array(val_labels, dtype=np.int32)

# Shuffle the combined training examples.
order = rng.permutation(len(train_paths))
train_paths = train_paths[order]
train_labels = train_labels[order]

print("\nTotal training images:", len(train_paths))
print("Total validation images:", len(val_paths))

# Load and resize RGB images.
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

def make_dataset(paths, labels, training=False):
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))

    if training:
        ds = ds.shuffle(
            len(paths),
            seed=SEED,
            reshuffle_each_iteration=True,
        )

    ds = ds.map(
        load_image,
        num_parallel_calls=tf.data.AUTOTUNE,
    )
    ds = ds.batch(BATCH_SIZE)
    ds = ds.prefetch(tf.data.AUTOTUNE)
    return ds

train_ds = make_dataset(train_paths, train_labels, training=True)
val_ds = make_dataset(val_paths, val_labels)

# Load the existing 38-class model.
print("\nLoading original model...")
model = tf.keras.models.load_model(MODEL_PATH)

# Find the nested MobileNetV3 backbone.
backbones = [
    layer for layer in model.layers
    if isinstance(layer, tf.keras.Model)
]

if not backbones:
    raise RuntimeError(
        "Could not find the nested MobileNetV3 backbone."
    )

backbone = backbones[0]
backbone.trainable = True

# Fine-tune only the last 25 backbone layers.
for layer in backbone.layers[:-25]:
    layer.trainable = False

# Keep Batch Normalization stable with this small dataset.
for layer in backbone.layers:
    if isinstance(layer, tf.keras.layers.BatchNormalization):
        layer.trainable = False

print("Backbone:", backbone.name)
print("Trainable backbone layers:", sum(
    layer.trainable for layer in backbone.layers
))

# Balanced weights across the combined training dataset.
weights = compute_class_weight(
    class_weight="balanced",
    classes=np.arange(len(class_names)),
    y=train_labels,
)

class_weights = {
    i: float(weight)
    for i, weight in enumerate(weights)
}

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

REPORT_DIR.mkdir(exist_ok=True)

callbacks = [
    tf.keras.callbacks.ModelCheckpoint(
        str(OUTPUT_PATH),
        monitor="val_accuracy",
        mode="max",
        save_best_only=True,
        verbose=1,
    ),
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=2,
        restore_best_weights=True,
        verbose=1,
    ),
    tf.keras.callbacks.CSVLogger(
        str(REPORT_DIR / "finetune_history.csv")
    ),
    tf.keras.callbacks.TerminateOnNaN(),
]

print("\nStarting fine-tuning...")

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    class_weight=class_weights,
    callbacks=callbacks,
)

# Restore the best validation-accuracy checkpoint.
best_model = tf.keras.models.load_model(OUTPUT_PATH)

val_loss, val_accuracy = best_model.evaluate(
    val_ds,
    verbose=1,
)

metrics = {
    "model": "MobileNetV3Small PlantDoc fine-tuned",
    "training_images": int(len(train_paths)),
    "validation_images": int(len(val_paths)),
    "plantdoc_training_images": int(plantdoc_train_count),
    "plantdoc_validation_images": int(plantdoc_val_count),
    "validation_loss": float(val_loss),
    "validation_accuracy": float(val_accuracy),
    "epochs_completed": len(history.history["loss"]),
}

with open(REPORT_DIR / "finetune_metrics.json", "w") as f:
    json.dump(metrics, f, indent=4)

print("\n========== FINE-TUNING COMPLETE ==========")
print("Validation accuracy:", round(val_accuracy * 100, 2), "%")
print("Saved model:", OUTPUT_PATH)
print("Saved metrics:", REPORT_DIR / "finetune_metrics.json")
