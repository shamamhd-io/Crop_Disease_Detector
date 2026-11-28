import json
from pathlib import Path

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image


# Step 1: Project paths and settings
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "plant_disease_int8.tflite"
LABELS_PATH = BASE_DIR / "reports" / "class_names.json"

IMAGE_SIZE = (160, 160)
CONFIDENCE_THRESHOLD = 0.60


# Step 2: Page configuration
st.set_page_config(
    page_title="Crop Disease Detector",
    page_icon="🌱",
    layout="centered"
)


# Step 3: Load model and labels
@st.cache_resource
def load_model():
    interpreter = tf.lite.Interpreter(
        model_path=str(MODEL_PATH),
        experimental_op_resolver_type=(
            tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES
        )
    )
    interpreter.allocate_tensors()
    return interpreter


@st.cache_data
def load_labels():
    with open(LABELS_PATH, "r") as file:
        return json.load(file)


# Step 4: Image preprocessing
def preprocess_image(image):
    image = image.convert("RGB").resize(IMAGE_SIZE)
    image_array = np.asarray(image, dtype=np.uint8)
    return np.expand_dims(image_array, axis=0)


# Step 5: Model prediction
def predict(image, interpreter):
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    input_data = preprocess_image(image)

    interpreter.set_tensor(
        input_details[0]["index"],
        input_data
    )

    interpreter.invoke()

    output = interpreter.get_tensor(
        output_details[0]["index"]
    )

    scale, zero_point = output_details[0]["quantization"]

    probabilities = (
        output.astype(np.float32) - zero_point
    ) * scale

    probabilities = probabilities[0]

    top_indices = np.argsort(probabilities)[::-1][:3]

    return [
        (int(index), float(probabilities[index]))
        for index in top_indices
    ]


# Step 6: Format predicted labels
def format_label(label):
    crop, disease = label.split("___", 1)

    crop = crop.replace("_", " ").replace(",", "")
    disease = disease.replace("_", " ").replace(",", "")

    return crop.title(), disease.title()


# Step 7: Bilingual advice
def get_advice(disease, language):
    healthy = "healthy" in disease.lower()

    if language == "Telugu":
        if healthy:
            return (
                "ఆకు ఆరోగ్యంగా కనిపిస్తోంది. సరైన నీరు, పోషకాలు "
                "అందిస్తూ మొక్కను క్రమం తప్పకుండా పర్యవేక్షించండి."
            )

        return (
            "ప్రభావిత ఆకులను జాగ్రత్తగా పరిశీలించండి. అవసరమైతే "
            "తీవ్రంగా దెబ్బతిన్న ఆకులను వేరు చేయండి. మొక్కల మధ్య "
            "గాలి ప్రసరణ ఉండేలా చూసుకోండి. సరైన చికిత్స కోసం "
            "స్థానిక వ్యవసాయ నిపుణుడిని సంప్రదించండి."
        )

    if healthy:
        return (
            "The leaf appears healthy according to the model. "
            "Continue proper watering, balanced nutrition, "
            "and regular monitoring."
        )

    return (
        "Inspect affected leaves carefully. Separate severely "
        "damaged leaves where appropriate. Maintain good airflow "
        "and avoid unnecessary leaf wetness. Consult a local "
        "agricultural expert before choosing a treatment."
    )


# Step 8: Interface
st.title("🌱 Crop Disease Detector")

st.caption(
    "Mobile Edge AI | Offline-first plant disease screening"
)

st.success(
    "🟢 Local AI model loaded — image predictions run offline."
)

st.write(
    "Upload a clear photograph of a plant leaf to screen "
    "for possible diseases."
)

language = st.selectbox(
    "Select Language / భాషను ఎంచుకోండి",
    ["English", "Telugu"]
)

if language == "Telugu":
    st.info(
        "ఆకును స్పష్టంగా, మంచి వెలుతురులో ఫోటో తీసి అప్‌లోడ్ చేయండి."
    )
else:
    st.info(
        "For better image quality, photograph one leaf clearly "
        "in natural light with minimal background clutter."
    )

uploaded_file = st.file_uploader(
    "Upload Leaf Image",
    type=["jpg", "jpeg", "png"]
)


# Step 9: Prediction workflow
if uploaded_file is not None:

    try:
        image = Image.open(uploaded_file).convert("RGB")

        st.image(
            image,
            caption="Uploaded Leaf Image",
            use_container_width=True
        )

        if st.button("🔍 Detect Disease", type="primary"):

            with st.spinner("Analyzing leaf image..."):

                interpreter = load_model()
                labels = load_labels()

                predictions = predict(image, interpreter)

                best_index, best_confidence = predictions[0]
                best_label = labels[best_index]

                crop, disease = format_label(best_label)

            st.divider()
            st.subheader("Prediction Results")

            # Confidence is not proof of diagnostic reliability.
            if best_confidence < CONFIDENCE_THRESHOLD:
                st.warning(
                    "The model is uncertain about this prediction. "
                    "Try another clear photograph or consult an expert."
                )
            else:
                st.info(
                    "The model found a possible match. "
                    "This prediction is not a confirmed diagnosis."
                )

            st.metric("Detected Crop", crop)

            st.metric(
                "Possible Condition",
                disease
            )

            st.metric(
                "Model Score",
                f"{best_confidence * 100:.2f}%"
            )

            st.caption(
                "Model score represents the model's output, "
                "not the probability that the diagnosis is correct."
            )

            st.subheader("Top 3 Model Predictions")

            for index, confidence in predictions:

                label_crop, label_disease = format_label(
                    labels[index]
                )

                st.write(
                    f"**{label_crop} — {label_disease}**"
                )

                st.progress(
                    max(0.0, min(1.0, confidence))
                )

                st.caption(
                    f"Model score: {confidence * 100:.2f}%"
                )

            st.divider()

            st.subheader("Recommended Precautions")

            st.info(
                get_advice(disease, language)
            )

            st.subheader("Important Limitations")

            st.warning(
                "This model was primarily trained using PlantVillage "
                "images. Evaluation on the separate PlantDoc test subset "
                "showed limited performance on different real-world "
                "image conditions. Predictions may be incorrect, "
                "including high-score predictions."
            )

            if language == "Telugu":
                st.caption(
                    "ఇది AI ఆధారిత అంచనా మాత్రమే. ఇది నిర్ధారిత "
                    "వ్యాధి నిర్ధారణ కాదు. మందులు వాడే ముందు "
                    "వ్యవసాయ నిపుణుడిని సంప్రదించండి."
                )
            else:
                st.caption(
                    "This tool is for educational screening only. "
                    "It is not a confirmed field diagnosis or a "
                    "substitute for professional agricultural advice. "
                    "Do not apply pesticides based only on this result."
                )

    except Exception as error:
        st.error(f"Prediction failed: {error}")

else:
    st.info("Please upload a leaf image to get started.")

st.divider()

st.caption(
    "Crop Disease Detector | Mobile Edge AI | "
    "Designed for offline use"
)
