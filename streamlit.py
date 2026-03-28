# utils/labels.py
CLASS_NAMES = [
    "Daisy",
    "Dandelion",
    "Rose",
    "Sunflower",
    "Tulip"
]


# utils/image_utils.py
import requests
from PIL import Image
import numpy as np
import tensorflow as tf
from io import BytesIO

IMG_SIZE = (224, 224)  # AJUSTA según tu modelo

def load_image_from_url(url: str):
    response = requests.get(url, timeout=10)
    response.raise_for_status()
    image = Image.open(BytesIO(response.content)).convert("RGB")
    return image

def preprocess_image(image):
    image = image.resize(IMG_SIZE)
    img_array = np.array(image) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    return img_array


import streamlit as st
import tensorflow as tf
import numpy as np

from utils.image_utils import load_image_from_url, preprocess_image
from utils.labels import CLASS_NAMES

# CONFIG
st.set_page_config(
    page_title="Clasificador de Flores",
    page_icon="🌸",
    layout="centered"
)

# CARGA DEL MODELO
@st.cache_resource
def load_model():
    return tf.keras.models.load_model(
        "flower_model.keras"
    )

model = load_model()

# UI
st.title("🌸 Clasificador de Flores")
st.markdown(
    "Pega el **link de una imagen** y el modelo identificará qué flor es."
)

url = st.text_input("🔗 URL de la imagen")

if st.button("Clasificar flor"):
    if not url:
        st.warning("Por favor ingresa una URL válida.")
    else:
        try:
            image = load_image_from_url(url)
            st.image(image, caption="Imagen cargada", use_column_width=True)

            img_tensor = preprocess_image(image)
            predictions = model.predict(img_tensor)

            class_idx = np.argmax(predictions)
            confidence = float(np.max(predictions)) * 100

            st.success(
                f"🌼 **Flor detectada:** {CLASS_NAMES[class_idx]}"
            )
            st.info(
                f"📊 **Confianza:** {confidence:.2f}%"
            )

        except Exception as e:
            st.error("No se pudo procesar la imagen.")
            st.exception(e)


