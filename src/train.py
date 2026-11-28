import json
from pathlib import Path

import numpy as np
import tensorflow as tf

from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

DATA_DIR = Path(
    "data/raw/plantvillage/Plant_leave_diseases_dataset_without_augmentation"
)

IMAGE_SIZE = 160
BATCH_SIZE = 32
EPOCHS = 5
SEED = 42
AUTOTUNE = tf.data.AUTOTUNE

tf.keras.utils.set_random_seed(SEED)

print("TensorFlow:", tf.__version__)
print("Devices:", tf.config.list_physical_devices())

print("\nCollecting image paths...")
class_names = sorted(
    folder.name
    for folder in DATA_DIR.iterdir()
    if folder.is_dir() and folder.name != "Background_without_leaves"
)

assert len(class_names) == 38, f"Expected 38 classes, found {len(class_names)}"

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

print("Total images:", len(image_paths))
print("Number of classes:", len(class_names))

print("\nCreating stratified train/validation split...")
X_train, X_val, y_train, y_val = train_test_split(
    image_paths,
    labels,
    test_size=0.2,
    random_state=SEED,
    stratify=labels,
)

print("Training images:", len(X_train))
print("Validation images:", len(X_val))

print("\nValidation images per class:")
for index, class_name in enumerate(class_names):
    count = int(np.sum(y_val == index))
    print(f"{class_name}: {count}")

with open("reports/class_names.json", "w") as file:
    json.dump(class_names, file, indent=4)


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


def create_dataset(paths, dataset_labels, training=False):
    dataset = tf.data.Dataset.from_tensor_slices(
        (paths, dataset_labels)
    )

    if training:
        dataset = dataset.shuffle(
            buffer_size=len(paths),
            seed=SEED,
            reshuffle_each_iteration=True,
        )

    dataset = dataset.map(
        load_image,
        num_parallel_calls=AUTOTUNE,
    )

    dataset = dataset.batch(BATCH_SIZE)
    dataset = dataset.prefetch(AUTOTUNE)

    return dataset


print("\nBuilding TensorFlow datasets...")
train_ds = create_dataset(X_train, y_train, training=True)
val_ds = create_dataset(X_val, y_val)

print("\nCalculating class weights...")
weights = compute_class_weight(
    class_weight="balanced",
    classes=np.arange(len(class_names)),
    y=y_train,
)

class_weights = {
    i: float(weight)
    for i, weight in enumerate(weights)
}

print("\nLoading MobileNetV3Small...")
base_model = tf.keras.applications.MobileNetV3Small(
    input_shape=(IMAGE_SIZE, IMAGE_SIZE, 3),
    include_top=False,
    weights="imagenet",
    include_preprocessing=True,
)

base_model.trainable = False

data_augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.08),
    tf.keras.layers.RandomZoom(0.1),
    tf.keras.layers.RandomContrast(0.1),
])

inputs = tf.keras.Input(shape=(IMAGE_SIZE, IMAGE_SIZE, 3))

x = data_augmentation(inputs)
x = base_model(x, training=False)
x = tf.keras.layers.GlobalAveragePooling2D()(x)
x = tf.keras.layers.Dropout(0.3)(x)

outputs = tf.keras.layers.Dense(
    len(class_names),
    activation="softmax",
)(x)

model = tf.keras.Model(inputs, outputs)

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

model.summary()

callbacks = [
    tf.keras.callbacks.ModelCheckpoint(
        "models/best_model.keras",
        monitor="val_accuracy",
        save_best_only=True,
        mode="max",
        verbose=1,
    ),
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=2,
        restore_best_weights=True,
        verbose=1,
    ),
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.2,
        patience=1,
        min_lr=1e-6,
        verbose=1,
    ),
    tf.keras.callbacks.CSVLogger(
        "reports/training_history.csv"
    ),
]

print("\nStarting training...")
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    class_weight=class_weights,
    callbacks=callbacks,
)

model.save("models/final_model.keras")

print("\nTraining completed successfully!")
print("Best model: models/best_model.keras")
print("Final model: models/final_model.keras")
print("Class names: reports/class_names.json")
print("Training history: reports/training_history.csv")
