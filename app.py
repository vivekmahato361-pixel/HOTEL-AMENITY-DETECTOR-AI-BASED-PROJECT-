"""
Streamlit App - Hotel Room Amenity Verification
-------------------------------------------------
Run with:
    streamlit run app.py
"""

import streamlit as st
from PIL import Image

from detector import detect_amenities, AMENITY_MAP
from checklist import build_checklist

st.set_page_config(page_title="Hotel Room Amenity Detector", page_icon="🏨", layout="centered")

st.title("🏨 Hotel Room Amenity Detector")
st.write(
    "Upload a hotel room photo, select the amenities the listing **claims** to have, "
    "and this tool checks which ones are actually visible in the photo."
)

# --- Step 1: Upload image ---
uploaded_file = st.file_uploader("Upload a hotel room photo", type=["jpg", "jpeg", "png"])

# --- Step 2: Select claimed amenities ---
all_possible_amenities = list(AMENITY_MAP.values()) + ["Air Conditioner", "Geyser / Water Heater", "Wardrobe"]
claimed = st.multiselect(
    "Select the amenities this listing CLAIMS to have:",
    options=all_possible_amenities,
)

run_button = st.button("Run Detection", type="primary")

if run_button:
    if uploaded_file is None:
        st.warning("Please upload a room photo first.")
    elif not claimed:
        st.warning("Please select at least one claimed amenity.")
    else:
        image = Image.open(uploaded_file).convert("RGB")

        with st.spinner("Detecting amenities..."):
            annotated_image, detected = detect_amenities(image)
            checklist, match_score = build_checklist(claimed, detected)

        st.image(annotated_image, caption="Detected objects", use_container_width=True)

        st.subheader(f"Match Score: {match_score}%")
        st.progress(match_score / 100)

        st.subheader("Checklist")
        for item in checklist:
            if item["found"]:
                st.success(f"✅ {item['amenity']} — found ({item['confidence']}% confidence)")
            else:
                st.error(f"❌ {item['amenity']} — not detected")

        if match_score < 100:
            st.info(
                "Note: Air Conditioner, Geyser, and Wardrobe are not in the pretrained "
                "model's vocabulary, so they will always show as 'not detected' unless "
                "you add a fine-tuned model (see README's Future Scope)."
            )

st.divider()
st.caption(
    "Built with YOLOv8 (Ultralytics), pretrained on the COCO dataset. "
    "AC units, geysers, and wardrobes require custom training - see README."
)
