# 🤖 PLD Detector V2: AI-Powered Potato Leaf Disease Detection

This project is an advanced, cloud-deployed version of an original internship project. It's a full-stack web application that uses deep learning to classify potato leaf diseases and leverages generative AI to provide instant treatment recommendations.

**Live Application URL:** `https://sai-pld-detector-v2-azhu8hyapao4e6b4.azurewebsites.net` (or your app's URL) (currently unavailable due to expiration of my azure student credits)

![Demo Screenshot](https://i.imgur.com/example.png) ---

## ## ✨ Features

* **High-Accuracy Model:** Uses an `EfficientNetB0` CNN, fine-tuned to achieve **94.27% accuracy** on the test dataset.
* **Disease Classification:** Accurately classifies leaves into three categories:
    * 🍂 Early Blight
    * 🍁 Late Blight
    * 🍃 Healthy
* **Generative AI Recommendations:** Connects to the **Google Gemini API** (`gemini-2.5-flash`) to provide users with concise, 3-step management and treatment plans for detected diseases.
* **Persistent History:** All predictions are logged with a timestamp to a **MongoDB Atlas** cloud database for tracking.
* **Dual Input:** Supports both static file uploads and live webcam capture.
* **Cloud Deployed:** Fully deployed and accessible online via **Microsoft Azure App Service**.

---

## ## 🛠️ Technology Stack

* **AI/ML:** TensorFlow (Keras), EfficientNetB0, NumPy, OpenCV, Pillow
* **Web Framework:** Streamlit
* **Generative AI:** Google Gemini API (`google-genai`)
* **Database:** MongoDB (Atlas), Pymongo
* **Cloud Platform:** Microsoft Azure App Service (Linux, Python 3.11+)

---

## ## 🚀 Getting Started (Local Setup)

You can run this application on your local machine.

### 1. Prerequisites
* Python 3.10+
* Git
* A [Google AI Studio API Key](https://aistudio.google.com/app/apikey)
* A [MongoDB Atlas](https://www.mongodb.com/cloud/atlas) free cluster (M0)

### 2. Clone the Repository
```bash
git clone [https://github.com/azurewiz/PLD_DETECTOR_V2.git](https://github.com/azurewiz/PLD_DETECTOR_V2.git)
cd PLD_DETECTOR_V2
