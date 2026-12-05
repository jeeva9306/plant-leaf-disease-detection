from flask import Flask, render_template, request
import tensorflow as tf
import numpy as np
from PIL import Image
import os
import json
from werkzeug.utils import secure_filename

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "plant_leaf_disease_model.keras")
UPLOAD_FOLDER = "/tmp/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

model = tf.keras.models.load_model(MODEL_PATH)

with open(os.path.join(BASE_DIR, "class_names.json"), "r") as f:
    class_names = json.load(f)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/upload")
def upload():
    return render_template("upload.html")
@app.route("/info")
def info():
    return render_template("info.html")

@app.route("/about")
def about():
    return render_template("about.html")


@app.route("/project")
def project():
    return render_template("project.html")


@app.route("/how")
def how():
    return render_template("how.html")


@app.route("/technology")
def technology():
    return render_template("technology.html")


@app.route("/contact")
def contact():
    return render_template("contact.html")
@app.route("/predict", methods=["POST"])
def predict():
    file = request.files.get("leaf_image")

    if not file or file.filename == "":
        return "Please select a leaf image."

    filename = secure_filename(file.filename)
    image_path = os.path.join(UPLOAD_FOLDER, filename)
    file.save(image_path)

    image = Image.open(image_path).convert("RGB")
    image = image.resize((224, 224))

    image_array = np.array(image) / 255.0
    image_array = np.expand_dims(image_array, axis=0)

    prediction = model.predict(image_array)
    predicted_class = int(np.argmax(prediction))

    disease_name = class_names[predicted_class]
    disease_name = disease_name.replace("___", " - ").replace("_", " ")

    return render_template("result.html", disease_name=disease_name)


if __name__ == "__main__":
    app.run(debug=True)
