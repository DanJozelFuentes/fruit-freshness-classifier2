import streamlit as st
import numpy as np
from PIL import Image
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.resnet50 import preprocess_input

st.set_page_config(
    page_title="Fruit Freshness Classifier",
    layout="centered"
)

st.title("Fruit Freshness Classifier")
st.write("Check if an apple, banana, or strawberry is fresh or rotten.")

@st.cache_resource
def load_ai_model():
    return load_model("resnet50_model.keras")

model = load_ai_model()

class_names = [
    "fresh_apple",
    "fresh_banana",
    "fresh_strawberry",
    "rotten_apple",
    "rotten_banana",
    "rotten_strawberry"
]

uploaded_file = st.file_uploader(
    "Upload a fruit image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")
    
    st.image(
        image,
        caption="Uploaded Fruit",
        use_container_width=True
    )

    if st.button("Classify Fruit"):
        
        img = image.resize((224, 224))
        
        img_array = np.array(img)
        
        img_array = np.expand_dims(img_array, axis=0)
        
        img_array = preprocess_input(img_array)

        prediction = model.predict(img_array)
        
        index = np.argmax(prediction[0])
        
        confidence = np.max(prediction[0]) * 100

        result = class_names[index].replace("_", " ").title()

        st.subheader("Result")
        
        st.success(result)
        
        st.write(f"Confidence: {confidence:.2f}%")

else:
    st.info("Please upload an image to start.")