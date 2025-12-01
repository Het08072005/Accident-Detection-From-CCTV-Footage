import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import requests
from io import BytesIO

# Load model
model = tf.keras.models.load_model("accident_detection_model.keras", compile=False)

img_height, img_width = 256, 256
class_names = ["Accident", "No Accident"]

st.title("CCTV Accident Detection App")

st.write("Upload an image or provide an image URL")

# Option 1: Upload local file
uploaded_file = st.file_uploader("Choose an image...", type=["jpg","jpeg","png"])

# Option 2: Enter image URL
image_url = st.text_input("Or enter an image URL:")

img = None
if uploaded_file is not None:
    img = Image.open(uploaded_file).convert("RGB")
elif image_url:
    try:
        response = requests.get(image_url)
        img = Image.open(BytesIO(response.content)).convert("RGB")
    except:
        st.error("Unable to load image from the URL.")

if img is not None:
    st.image(img, caption='Input Image', use_container_width=True)

    # Preprocess
    img_array = np.array(img.resize((img_height, img_width)))/255.0
    img_array = np.expand_dims(img_array, axis=0)

    # Predict
    prediction = model.predict(img_array)
    predicted_label = class_names[int(prediction[0][0] >= 0.5)]
    st.markdown(f"### Prediction: **{predicted_label}**")
