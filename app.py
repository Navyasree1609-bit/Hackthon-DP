from flask import Flask, request, render_template, jsonify
import joblib
import numpy as np
import random
from PIL import Image
import tensorflow as tf
from tensorflow.keras.models import load_model
import os
import requests

app = Flask(__name__)

# ---------------- TOKEN ---------------- #
HF_TOKEN = os.environ.get("HF_TOKEN")

# ---------------- CHATBOT API ---------------- #
API_URL = "https://api-inference.huggingface.co/models/google/flan-t5-base"

HEADERS = {
    "Authorization": f"Bearer {HF_TOKEN}",
    "Content-Type": "application/json"
}

def query_hf(user_message):
    try:
        payload = {
            "inputs": f"""
You are an expert agriculture advisor for Indian farmers.

Give short, practical and specific advice.

Question: {user_message}
Answer:
"""
        }

        response = requests.post(API_URL, headers=HEADERS, json=payload)

        print("STATUS:", response.status_code)
        print("RESPONSE:", response.text)

        if response.status_code == 200:
            data = response.json()

            if isinstance(data, list) and "generated_text" in data[0]:
                return data[0]["generated_text"]

        return None

    except Exception as e:
        print("API ERROR:", e)
        return None

# ---------------- FALLBACK CHATBOT ---------------- #
def smart_agri_chatbot(message):
    message = message.lower()

    if "summer" in message:
        return random.choice([
            "For summer, grow maize, sunflower, or groundnut.",
            "Summer crops include watermelon, cucumber, and maize."
        ])
    elif "winter" in message:
        return "Wheat and mustard are good winter crops."
    elif "soil" in message:
        return "Crop selection depends on soil type like black or red soil."
    elif "water" in message:
        return "Use drip irrigation to save water."
    else:
        return "Ask me about crops, soil, irrigation, or pests."

# ---------------- LOAD MODELS ---------------- #
crop_model = joblib.load('data/crop_model.pkl')

disease_model_path = 'data/disease_model.h5'
if os.path.exists(disease_model_path):
    disease_model = load_model(disease_model_path)
else:
    disease_model = None

class_names = [
    'Potato___Early_blight',
    'Potato___Late_blight',
    'Potato___healthy',
    'Tomato___Early_blight',
    'Tomato___Late_blight',
    'Tomato___healthy'
]

# ---------------- DISEASE ---------------- #
def predict_plant_disease(image_path):
    if disease_model is None:
        return "Model not loaded"

    image = Image.open(image_path).resize((224, 224))
    image = image.convert('RGB')

    img_array = np.array(image)
    img_array = tf.keras.applications.mobilenet_v2.preprocess_input(img_array)
    img_array = np.expand_dims(img_array, axis=0)

    predictions = disease_model.predict(img_array)
    predicted_class = np.argmax(predictions[0])
    confidence = predictions[0][predicted_class]

    return f"{class_names[predicted_class]} ({confidence:.2%})"

# ---------------- ROUTES ---------------- #
@app.route('/')
def home():
    return render_template('index.html')

@app.route('/crop')
def crop():
    return render_template('crop.html')
@app.route('/chatbot')
def chatbot():
    return render_template('chatbot.html')

@app.route('/disease')
def disease():
    return render_template('disease.html')

@app.route('/weather')
def weather():
    return render_template('weather.html')

# ---------------- CHAT ---------------- #
@app.route('/chat', methods=['POST'])
def chat():
    data = request.get_json()
    user_message = data.get("message")

    reply = None

    if HF_TOKEN:
        reply = query_hf(user_message)

    if not reply:
        reply = smart_agri_chatbot(user_message)

    return jsonify({"reply": reply})

# ---------------- CROP ---------------- #
# ---------------- CROP ---------------- #
@app.route('/recommend', methods=['POST'])
def recommend():
    N = float(request.form['N'])
    P = float(request.form['P'])
    K = float(request.form['K'])
    temperature = float(request.form['temperature'])
    humidity = float(request.form['humidity'])
    ph = float(request.form['ph'])
    rainfall = float(request.form['rainfall'])

    input_data = np.array([[N, P, K, temperature, humidity, ph, rainfall]])
    prediction = crop_model.predict(input_data)[0]

    return render_template(
        'result.html',
        crop=prediction,
        N=N,
        P=P,
        K=K,
        temperature=temperature,
        humidity=humidity,
        ph=ph,
        rainfall=rainfall
    )

# ---------------- DISEASE ROUTE ---------------- #
@app.route('/predict_disease', methods=['POST'])
def predict_disease():
    file = request.files['image']

    if file:
        temp_path = 'temp.jpg'
        file.save(temp_path)

        prediction = predict_plant_disease(temp_path)
        os.remove(temp_path)

        return render_template('disease.html', prediction=prediction)

    return render_template('disease.html', prediction="No file uploaded")

# ---------------- RUN ---------------- #
if __name__ == '__main__':
    app.run(debug=True)