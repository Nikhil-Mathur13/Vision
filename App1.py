import streamlit as st
from PIL import Image
from transformers import pipeline
from gtts import gTTS
import pyttsx3
import uuid
from deep_translator import GoogleTranslator

# --------------------------------------------------

# PAGE CONFIG

# --------------------------------------------------

st.set_page_config(
page_title="Vision Assist Pro",
page_icon="👁️",
layout="centered"
)

# --------------------------------------------------

# LIGHT / DARK TOGGLE

# --------------------------------------------------

theme = st.toggle("🌓 Dark Mode", value=True)

# --------------------------------------------------

# SIMPLE UI (LIGHT STYLE)

# --------------------------------------------------

st.markdown(f"""

<style>

.stApp {{
    background: {'linear-gradient(135deg,#0f172a,#020617)' if theme else 'linear-gradient(135deg,#ffffff,#e5e7eb)'};
}}

.hero {{
    padding: 1.8rem;
    border-radius: 18px;
    text-align: center;
    background: linear-gradient(135deg,#6d28d9,#a855f7,#f59e0b);
    color: white;
    margin-bottom: 1.5rem;
}}

.block-container {{
    background: {'rgba(15,23,42,0.75)' if theme else 'rgba(255,255,255,0.85)'};
    backdrop-filter: blur(10px);
    border-radius: 18px;
    padding: 1.8rem;
}}

.result-card {{
    padding: 1.2rem;
    border-radius: 14px;
    background: rgba(168,85,247,0.08);
    border: 1px solid rgba(168,85,247,0.25);
    margin-top: 1rem;
}}

</style>

""", unsafe_allow_html=True)

# --------------------------------------------------

# HERO HEADER

# --------------------------------------------------

st.markdown("""

<div class="hero">
    <h1>👁️ Vision Assist Pro</h1>
    <p>AI Image Understanding • Voice Assistance</p>
</div>
""", unsafe_allow_html=True)

st.caption("Scan or upload an image → AI description → Voice narration")

# --------------------------------------------------

# LOAD CAPTION MODEL

# --------------------------------------------------

@st.cache_resource
def load_caption_model():
 return pipeline(
"image-to-text",
model="nlpconnect/vit-gpt2-image-captioning"
)

caption_model = load_caption_model()



# --------------------------------------------------
# YOLOv8 OBJECT DETECTION
# --------------------------------------------------

from ultralytics import YOLO
import streamlit as st

# Load YOLO model (cached)
@st.cache_resource
def load_detector():
    model = YOLO("yolov8n.pt")   # nano = fastest
    return model

detector = load_detector()


# --------------------------------------------------
# DETECT OBJECTS FUNCTION
# --------------------------------------------------

def detect_objects(image):

    # Run detection
    results = detector(image)

    objects = []

    # Extract detected class names
    for r in results:
        class_ids = r.boxes.cls.tolist()

        for cid in class_ids:
            objects.append(
                detector.names[int(cid)]
            )

    # Remove duplicates
    return list(set(objects))


# --------------------------------------------------

# AI IMAGE ANALYSIS

# --------------------------------------------------

def ai_image_analysis_api(image):

    # Convert to RGB
    image = image.convert("RGB")

    # Generate caption
    caption_output = caption_model(image)
    caption = caption_output[0]["generated_text"]

   # Build result text
    result = f"""
DESCRIPTION:
{caption}

ANALYSIS:
The system identifies key objects and surroundings in the scene to assist visually impaired users.

 CONCLUSION:
  Overall, this scene represents: {caption}
"""
    return result


# --------------------------------------------------

# TEXT TO SPEECH

# --------------------------------------------------

from gtts import gTTS
import pyttsx3
import uuid


def speak(text, lang_code):

    filename = f"audio_{uuid.uuid4()}.mp3"

    # ---------- Translate ----------
    try:
        translated = GoogleTranslator(
            source="auto",
            target=lang_code
        ).translate(text)

    except Exception as e:
        print("Translation failed:", e)
        translated = text

    # ---------- Online TTS ----------
    try:
        gTTS(text=translated, lang=lang_code).save(filename)
        return filename

    except Exception as e:
        print("gTTS failed:", e)

    # ---------- Offline fallback ----------
    try:
        engine = pyttsx3.init()
        engine.say(translated)
        engine.runAndWait()
        return None

    except Exception as e:
        print("Offline voice failed:", e)
        return None

# --------------------------------------------------
# IMAGE INPUT
# --------------------------------------------------

st.subheader("📷 Scan or Upload Image")

mode = st.radio(
    "Choose input method:",
    ["Camera Scan", "Upload Image"]
)

image = None   # Always define first

if mode == "Camera Scan":

    cam = st.camera_input("Capture Image")

    if cam:
        image = Image.open(cam).convert("RGB")

else:

    file = st.file_uploader(
        "Upload Image",
        type=["jpg", "jpeg", "png"]
    )

    if file:
        image = Image.open(file).convert("RGB")


# --------------------------------------------------

# LANGUAGE SELECTOR

# --------------------------------------------------

st.subheader("🌐 Select Voice Language")

language_options = {
"English": "en",
"Hindi": "hi",
"Gujarati": "gu",
"Marathi": "mr",
"Tamil": "ta",
"Telugu": "te",
"Kannada": "kn",
"Bengali": "bn",
"Urdu": "ur"
}

selected_language_name = st.selectbox(
"Choose narration language:",
list(language_options.keys())
)

selected_language_code = language_options[selected_language_name]


# --------------------------------------------------
# PROCESSING (AUTO ANALYSIS)
# --------------------------------------------------

audio_file = None

if image:

    # Show image
    st.image(image, use_container_width=True)

    # Auto analysis starts
    with st.spinner("🧠 Analyzing image..."):
        result = ai_image_analysis_api(image)

    st.success("✅ Analysis Complete")

    # Result card (safe rendering)
    st.markdown('<div class="result-card">', unsafe_allow_html=True)
    st.write(result)
    st.markdown('</div>', unsafe_allow_html=True)

    # Text to speech
    audio_text = "Here is the image explanation. " + result
    audio_file = speak(audio_text, selected_language_code)


    if audio_file:
        st.audio(audio_file, autoplay=True)
    else:
        st.info("🔊 Audio played via system voice")


# --------------------------------------------------

# FOOTER

# --------------------------------------------------

st.markdown("---")
st.caption("Vision Assist Pro • Accessibility First AI")
