import streamlit as st
from ultralytics import YOLO
import json
import cv2
import numpy as np
from PIL import Image

# ---------- CONFIG ----------
MODEL_PATH = r"C:\Users\sree9\OneDrive\Desktop\FINAL YEAR PROJECT\runs\detect\train2\weights\best.pt"
SPECS_JSON = r"C:\Users\sree9\OneDrive\Desktop\FINAL YEAR PROJECT\firearm_specs_detailed.json"

# ---------- LOAD MODEL ----------
@st.cache_resource
def load_model():
    return YOLO(MODEL_PATH)

model = load_model()

# ---------- LOAD SPECS ----------
with open(SPECS_JSON, "r", encoding="utf-8") as f:
    firearm_specs = json.load(f)

# ---------- UI ----------
st.set_page_config(page_title="Weapon Detection System", layout="centered")
st.title("🔫 AI-Based Weapon Detection & Specification System")
st.write("Upload an image to detect firearms and view their specifications.")

uploaded_file = st.file_uploader("Upload Image", type=["jpg", "png", "jpeg"])

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")
    img_array = np.array(image)

    st.image(image, caption="Uploaded Image", use_container_width=True)

    if st.button("Detect Weapon"):
        results = model.predict(img_array, conf=0.2)

        detected = False

        for r in results:
            if r.boxes is None:
                continue

            for box in r.boxes:
                detected = True
                cls_id = int(box.cls[0])
                class_name = model.names[cls_id]

                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cv2.rectangle(img_array, (x1, y1), (x2, y2), (0, 255, 0), 2)

                st.success(f"Detected Weapon: {class_name}")

                specs = firearm_specs.get(class_name, {})
                if specs:
                    st.subheader("📌 Weapon Specifications")
                    for key, value in specs.items():
                        st.write(f"**{key}:** {value}")
                else:
                    st.warning("No specifications found for this weapon.")

        if detected:
            st.image(img_array, caption="Detection Result", use_container_width=True)
        else:
            st.error("No weapon detected in the image.")
