import os
import streamlit as st
from google import genai
from google.genai import types
from PIL import Image
import io
from dotenv import load_dotenv

load_dotenv()

# =========================================================
# Streamlit Setup
# =========================================================
st.set_page_config(page_title="Interior Design AI Editor", layout="wide")

st.title("🏡 Interior Design – AI Image Editor (Gemini)")
st.markdown("Upload an interior image and customize design using the dropdowns below.")

# =========================================================
# Sidebar - API Key + Debug
# =========================================================
with st.sidebar:
    st.header("⚙️ Settings")
    debug_mode = st.checkbox("Enable Debug Logs")

api_key = os.getenv("api_key")
client = genai.Client(api_key=api_key)

# =========================================================
# User Dropdown Inputs
# =========================================================
st.subheader("🎨 Choose Your Design Preferences")

col1, col2 = st.columns(2)

with col1:
    room_type = st.selectbox(
        "Room Type",
        ["Living Room", "Bedroom", "Kitchen", "Dining Room", "Office Space",
         "Bathroom", "Kids Room", "Home Theater"]
    )

    wall_color = st.selectbox(
        "Wall Color",
        ["White", "Teal", "Beige", "Dark Grey", "Olive Green", "Sky Blue"]
    )

with col2:
    floor_style = st.selectbox(
        "Flooring Style",
        ["Wooden", "Marble", "Concrete Finish", "Patterned Tiles", "Dark Walnut"]
    )

    lighting_style = st.selectbox(
        "Lighting Style",
        ["Warm Cozy Lights", "Modern Pendant Lights", "Soft Ambient Lighting", "Natural Daylight Boost"]
    )

# =========================================================
# File Upload
# =========================================================
uploaded_img = st.file_uploader("📤 Upload an interior room image", type=["png", "jpg", "jpeg"])

if uploaded_img:
    st.success("Image uploaded successfully!")

# =========================================================
# Prompt Builder
# =========================================================
def build_prompt():
    return (
        f"Transform this image into a **{room_type}**.\n"
        f"Apply the following design changes:\n"
        f"- Wall color: **{wall_color}**.\n"
        f"- Flooring style: **{floor_style}**.\n"
        f"- Lighting style: **{lighting_style}**.\n"
        f"Preserve furniture layout, room perspective, realism and proportions. "
        f"Enhance the visual quality without altering the core structure."
    )

prompt_text = build_prompt()

# =========================================================
# Helper: Convert Gemini image → PIL
# =========================================================
def safe_streamlit_image(gemini_img_part):
    raw_bytes = gemini_img_part.inline_data.data
    return Image.open(io.BytesIO(raw_bytes))

# =========================================================
# Process Button
# =========================================================
if st.button("✨ Generate Edited Interior Design", use_container_width=True):

    if not uploaded_img:
        st.error("Please upload an image first.")
        st.stop()

    try:
        img_bytes = uploaded_img.read()

        # Convert uploaded file → Gemini part
        image_part = types.Part.from_bytes(
            data=img_bytes,
            mime_type=uploaded_img.type
        )

        # Call Gemini Vision Model
        response = client.models.generate_content(
            model="gemini-2.5-flash-image",
            contents=[image_part, prompt_text],
        )

        st.subheader("🖼️ Result")

        # Left/Right Layout
        col_left, col_right = st.columns(2)

        with col_left:
            st.markdown("### 📥 Uploaded Image")
            st.image(img_bytes, use_container_width=True)

        found_image = False

        with col_right:
            st.markdown("### 🎨 AI Edited Interior")

            for part in response.parts:
                if getattr(part, "inline_data", None):
                    fixed_img = safe_streamlit_image(part)
                    st.image(fixed_img, use_container_width=True)
                    found_image = True

            if not found_image:
                st.error("No image returned by Gemini. Enable debug logs to inspect the response.")

        # Debug Logs
        if debug_mode:
            with st.expander("📜 Debug Logs"):
                st.write(response)

    except Exception as e:
        st.error("An internal error occurred. Check debug logs.")
        if debug_mode:
            st.exception(e)
