import streamlit as st
from PIL import Image

st.title("AI Cataract Detection System")

st.write("Upload Slit Lamp Eye Image")

uploaded_file = st.file_uploader("Upload Eye Image", type=["jpg","png","jpeg"])

if uploaded_file is not None:
    
    image = Image.open(uploaded_file)

    st.image(image, caption="Uploaded Image", use_column_width=True)

    st.success("Image uploaded successfully")