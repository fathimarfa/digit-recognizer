#import libraries 
import streamlit as st
import numpy as np
from PIL import Image, ImageOps
from tensorflow import keras
from streamlit_drawable_canvas import st_canvas

st.set_page_config(
    page_title="Handwritten Digit Recognizer",
    page_icon="✏️",
    layout="centered"
)

@st.cache_resource
def load_model():
    return keras.models.load_model("model/digital_model.h5")

model = load_model()

def preprocess_image(img_data):
    # Convert RGBA to grayscale
    img_pil = Image.fromarray(img_data.astype("uint8"), "RGBA").convert("L")

    # Invert colors → black background, white digit (like MNIST)
    img_pil = ImageOps.invert(img_pil)

    # Crop tightly around the digit
    bbox = img_pil.getbbox()
    if bbox:
        img_pil = img_pil.crop(bbox)

    # Add padding so digit is centered (like MNIST)
    img_pil = ImageOps.expand(img_pil, border=40, fill=0)

    # Resize to 28x28
    img_pil = img_pil.resize((28, 28), Image.LANCZOS)

    # Normalize to 0-1
    img_array = np.array(img_pil).astype("float32") / 255.0

    return img_array, img_pil

st.title("✏️ HELLO! This is Arfa's Handwritten Digit Recognizer")
st.markdown("Draw a digit (0–9) in the box below and see the prediction!")
st.markdown("---")

col1, col2 = st.columns(2)

with col1:
    st.subheader("🖊️ Draw Here")
    canvas_result = st_canvas(
        fill_color="white",
        stroke_width=20,
        stroke_color="black",
        background_color="white",
        height=280,
        width=280,
        drawing_mode="freedraw",
        key="canvas"
    )

with col2:
    st.subheader("🔍 Prediction")

    if canvas_result.image_data is not None:
        img_array, img_pil = preprocess_image(canvas_result.image_data)

        if img_array.max() > 0.1:
            # Show what model sees
            st.image(img_array, caption="What model sees (28x28)", width=140)

            # Predict
            img_input = img_array.reshape(1, 28, 28, 1)
            predictions = model.predict(img_input, verbose=0)
            predicted_digit = np.argmax(predictions)
            confidence = predictions[0][predicted_digit] * 100

            st.markdown(f"### Predicted: **{predicted_digit}**")
            st.markdown(f"### Confidence: **{confidence:.2f}%**")

        else:
            st.info("👆 Draw a digit on the left")
    else:
        st.info("👆 Draw a digit on the left")

st.markdown("---")
st.caption("Model trained on MNIST dataset | CNN | 99.35% Accuracy")