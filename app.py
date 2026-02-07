from flask import Flask, render_template, request
import tensorflow as tf
import numpy as np
import os
from PIL import Image

app = Flask(__name__)

# --------------------------------
# Upload folder
# --------------------------------
UPLOAD_FOLDER = "static/uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

# --------------------------------
# Load trained model
# --------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))  # folder where app.py is
MODEL_PATH = os.path.join(BASE_DIR, "trained_plant_disease_model.keras")

model = tf.keras.models.load_model(MODEL_PATH)


# --------------------------------
# Class names (must match training)
# --------------------------------
CLASS_NAMES = ['Healthy', 'Powdery', 'Rust']

# --------------------------------
# Image Prediction Function
# --------------------------------
def model_prediction(image_path):
    image = Image.open(image_path).convert("RGB")
    image = image.resize((128, 128))
    img_array = np.array(image) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    predictions = model.predict(img_array)
    predicted_class = np.argmax(predictions)

    return CLASS_NAMES[predicted_class]

# --------------------------------
# Routes
# --------------------------------
@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    image_path = None

    if request.method == "POST":

        if "file" not in request.files:
            return render_template("index.html",
                                   prediction="No file uploaded",
                                   image_path=None)

        file = request.files["file"]

        if file.filename == "":
            return render_template("index.html",
                                   prediction="No file selected",
                                   image_path=None)

        # Save uploaded image
        image_path = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
        file.save(image_path)

        # Run prediction
        prediction = model_prediction(image_path)

    return render_template("index.html",
                           prediction=prediction,
                           image_path=image_path)

# --------------------------------
# Run App
# --------------------------------
if __name__ == "__main__":
    app.run(debug=True)
