import os
import streamlit as st
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.applications.efficientnet import preprocess_input
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout
from tensorflow.keras.models import Sequential
from tensorflow.keras.preprocessing.image import img_to_array
from PIL import Image
import pymongo
from google import genai  # <-- NEW, SIMPLER IMPORT
import datetime

# Set Page Configuration
st.set_page_config(page_title="PLD Detector V2", page_icon="🥔", layout="wide")

# --- Model Loading (EfficientNetB0) ---
@st.cache_resource
def build_model():
    base_model = EfficientNetB0(weights="imagenet", include_top=False, input_shape=(224, 224, 3))
    base_model.trainable = False
    model = Sequential([
        base_model,
        GlobalAveragePooling2D(),
        Dense(128, activation='relu'),
        Dropout(0.4),
        Dense(3, activation='softmax')
    ])
    try:
        model.load_weights("models/potato_leaf_model_v2_best.h5")
        return model
    except Exception as e:
        st.error(f"Error loading model weights: {e}")
        return None

model = build_model()
if model is None:
    st.stop()

# --- Database (MongoDB) Connection ---
@st.cache_resource
def init_connection():
    try:
        client = pymongo.MongoClient(st.secrets["MONGO_URI"])
        db = client.pld_app
        return db.predictions
    except Exception as e:
        st.error(f"Failed to connect to MongoDB: {e}")
        return None

predictions_collection = init_connection()

# --- Google Gemini AI Client (NEW VERSION) ---
@st.cache_resource
def init_gemini_client():
    try:
        # Manually set the environment variable from Streamlit's secrets
        os.environ["GOOGLE_API_KEY"] = st.secrets["GOOGLE_API_KEY"] # <-- THIS IS THE FIX
        
        # Now, genai.Client() will automatically find and use the key
        client = genai.Client() 
        return client
    except Exception as e:
        st.error(f"Failed to initialize Gemini client: {e}")
        return None

gemini_client = init_gemini_client()

# --- Custom CSS Styling ---
st.markdown("""
    <style>
        .main { background-color: #F0F2F6; }
        .stButton>button { background-color: #FF4B4B; color: white; border-radius: 10px; font-size: 18px; }
        .prediction-box { padding: 20px; border-radius: 10px; background-color: #ffffff; box-shadow: 0px 4px 10px rgba(0,0,0,0.1); text-align: center; }
        .recommendation-box { padding: 20px; border-radius: 10px; background-color: #E0F2F1; margin-top: 20px; }
    </style>
""", unsafe_allow_html=True)

# --- Sidebar for Navigation ---
st.sidebar.image("assets/potato-chips-23994.png")
st.sidebar.title("🔍 Navigation")
page_options = ["📂 Upload Image", "📸 Use Webcam", "📊 Prediction History", "ℹ️ About"]
page = st.sidebar.radio("Go to", page_options)

# --- Helper Functions ---
def get_recommendation(disease_name):
    if gemini_client is None:
        return "Recommendation service is unavailable."
    if disease_name == "🍃 Healthy":
        return "The leaf appears healthy. Continue regular monitoring and good agricultural practices."
    
    try:
        prompt = f"You are an agricultural assistant. Provide a simple 3-step management and non-chemical treatment plan for a farmer who has '{disease_name}' on their potato crops. Be concise."
        
        # --- NEW CLIENT SYNTAX ---
        response = gemini_client.models.generate_content(
            model="gemini-2.5-flash", # Using 1.5-flash, but you can use 2.5-flash
            contents=prompt
        )
        return response.text
    except Exception as e:
        return f"Could not retrieve recommendation: {e}"

def log_prediction(disease_name):
    if predictions_collection is not None:
        try:
            predictions_collection.insert_one({
                "disease": disease_name,
                "timestamp": datetime.datetime.now(datetime.UTC)
            })
        except Exception as e:
            st.warning(f"Failed to log prediction: {e}")

def predict_and_process(image):
    image_resized = image.resize((224, 224))
    img_array = img_to_array(image_resized)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = preprocess_input(img_array) 

    predictions = model.predict(img_array)
    classes = ["🍂 Early Blight", "🍁 Late Blight", "🍃 Healthy"]
    result = classes[np.argmax(predictions)]

    log_prediction(result)
    recommendation = get_recommendation(result)
    return result, recommendation

# --- All Pages (Keep as is) ---
if page == "📂 Upload Image":
    st.title("🥔 Potato Leaf Disease Detector V2")
    st.write("Upload an image, and the AI will classify the disease and provide recommendations.")
    uploaded_file = st.file_uploader("Choose an Image", type=["jpg", "png", "jpeg"])
    if uploaded_file:
        image = Image.open(uploaded_file)
        st.image(image, caption="📸 Uploaded Image", width=400)
        with st.spinner("🔍 Analyzing leaf..."):
            result, recommendation = predict_and_process(image)
        st.markdown(f"<div class='prediction-box'><h2>🌟 Prediction: {result}</h2></div>", unsafe_allow_html=True)
        st.markdown(f"<div class='recommendation-box'><h3>💡 AI Recommendation:</h3><p>{recommendation}</p></div>", unsafe_allow_html=True)

elif page == "📸 Use Webcam":
    st.title("📷 Live Potato Leaf Detection V2")
    st.write("Capture an image using your webcam.")
    picture = st.camera_input("Click to Capture Image")
    if picture:
        img = Image.open(picture)
        st.image(img, caption="📸 Captured Image", width=400)
        with st.spinner("🔍 Analyzing leaf..."):
            result, recommendation = predict_and_process(img)
        st.markdown(f"<div class='prediction-box'><h2>🌟 Prediction: {result}</h2></div>", unsafe_allow_html=True)
        st.markdown(f"<div class='recommendation-box'><h3>💡 AI Recommendation:</h3><p>{recommendation}</p></div>", unsafe_allow_html=True)

elif page == "📊 Prediction History":
    st.title("📊 Prediction History")
    st.write("Showing the 10 most recent predictions logged to the database.")
    if predictions_collection is not None:
        try:
            items = list(predictions_collection.find().sort("timestamp", -1).limit(10))
            if not items:
                st.info("No predictions logged yet.")
            else:
                history_data = [
                    {
                        "Disease": item["disease"],
                        "Timestamp (UTC)": item["timestamp"].strftime("%Y-%m-%d %H:%M:%S")
                    }
                    for item in items
                ]
                st.dataframe(history_data, use_container_width=True)
        except Exception as e:
            st.error(f"Error fetching history: {e}")
    else:
        st.error("Database connection is not available.")

else: # page == "ℹ️ About"
    st.title("ℹ️ About This Project (V2)")
    st.write("""
        This is an enhanced version of the original internship project.
        - 🔬 **Core Model:** CNN (EfficientNetB0) with 94.27% accuracy.
        - ☁️ **Cloud Deployment:** Hosted on Microsoft Azure App Service.
        - 💾 **Database:** Prediction history is logged to a MongoDB Atlas cluster.
        - 🤖 **Generative AI:** Treatment recommendations are provided by Google's Gemini API.
        - 🖥️ **Frontend:** Built with Streamlit.
    """)
    st.markdown("**Original Project Developer: Sai Arvind Arun**")