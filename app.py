from flask import Flask, render_template, request
import tensorflow as tf
import numpy as np
from PIL import Image
import os
import json
from io import BytesIO

app = Flask(__name__)

# --------------------------------
# PROJECT PATHS
# --------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    BASE_DIR,
    "plant_leaf_disease_model.keras"
)

CLASS_NAMES_PATH = os.path.join(
    BASE_DIR,
    "class_names.json"
)

# --------------------------------
# LOAD MODEL
# --------------------------------

model = tf.keras.models.load_model(MODEL_PATH)

with open(CLASS_NAMES_PATH, "r") as file:
    class_names = json.load(file)

# --------------------------------
# DISEASE INFORMATION
# --------------------------------

def get_disease_info(raw_name):

    name = raw_name.replace("___", " - ").replace("_", " ")
    lower_name = raw_name.lower()

    if "healthy" in lower_name:
        return {
            "about": "The plant leaf appears healthy based on the AI model prediction.",
            "causes": [
                "No visible disease condition was identified by the model."
            ],
            "symptoms": [
                "The leaf appears healthy.",
                "No major disease symptoms were identified."
            ],
            "spread": "No disease spread was identified in this prediction.",
            "prevention": [
                "Continue regular plant monitoring.",
                "Provide sufficient sunlight and water.",
                "Maintain healthy soil conditions."
            ],
            "treatment": [
                "No disease treatment is indicated by this prediction.",
                "Continue normal plant care."
            ],
            "tips": [
                "Remove damaged leaves when necessary.",
                "Check plants regularly.",
                "Maintain proper watering."
            ]
        }

    if "virus" in lower_name:
        disease_type = "Viral"
        causes = [
            "Infection by a plant virus.",
            "Transmission through infected plant material.",
            "Some viruses may spread through insect vectors."
        ]
        symptoms = [
            "Yellowing or discoloration of leaves.",
            "Mosaic-like patterns.",
            "Leaf curling or unusual growth."
        ]
        spread = "Some plant viruses spread through insect vectors, infected planting material, or contaminated tools."

    elif "bacterial" in lower_name:
        disease_type = "Bacterial"
        causes = [
            "Infection by plant-pathogenic bacteria.",
            "Spread through contaminated water or tools.",
            "Warm and wet conditions may encourage infection."
        ]
        symptoms = [
            "Leaf spots.",
            "Yellowing around affected areas.",
            "Water-soaked or damaged leaf tissue."
        ]
        spread = "Bacterial diseases can spread through splashing water, contaminated tools, and infected plant material."

    elif "mold" in lower_name or "mildew" in lower_name:
        disease_type = "Fungal"
        causes = [
            "Fungal infection.",
            "High humidity and poor air circulation.",
            "Excess moisture on leaves."
        ]
        symptoms = [
            "Mold-like growth or patches.",
            "Leaf discoloration.",
            "Yellow or damaged leaf areas."
        ]
        spread = "Fungal infections may spread through spores carried by wind, water, and infected plant material."

    elif "rust" in lower_name:
        disease_type = "Fungal"
        causes = [
            "Infection by rust-causing fungi.",
            "Moist environmental conditions.",
            "Spread of fungal spores."
        ]
        symptoms = [
            "Rust-colored spots on leaves.",
            "Yellowing around infected areas.",
            "Premature leaf damage."
        ]
        spread = "Rust fungi spread mainly through airborne spores and favorable environmental conditions."

    elif "blight" in lower_name:
        disease_type = "Blight"
        causes = [
            "Infection by a disease-causing pathogen.",
            "Favorable moisture and temperature conditions.",
            "Infected plant material."
        ]
        symptoms = [
            "Brown or dark leaf patches.",
            "Yellowing and drying.",
            "Damaged leaf tissue."
        ]
        spread = "Blight may spread through spores, infected plant material, water, or other pathogen-specific routes."

    elif "scab" in lower_name:
        disease_type = "Fungal"
        causes = [
            "Infection by scab-causing fungi.",
            "Wet weather conditions.",
            "Infected leaves or plant material."
        ]
        symptoms = [
            "Dark or rough spots on leaves.",
            "Discolored leaf areas.",
            "Leaf damage in severe cases."
        ]
        spread = "Scab pathogens can spread through spores and infected plant material."

    elif "rot" in lower_name:
        disease_type = "Rot"
        causes = [
            "Infection by disease-causing fungi or other pathogens.",
            "Moist conditions.",
            "Infected plant material."
        ]
        symptoms = [
            "Dark or discolored spots.",
            "Damaged plant tissue.",
            "Drying or deterioration."
        ]
        spread = "The spread depends on the pathogen and may involve spores, water, or infected plant material."

    else:
        disease_type = "Plant Disease"
        causes = [
            "A disease condition was identified by the AI model.",
            "Environmental conditions may influence disease development.",
            "Further inspection is recommended."
        ]
        symptoms = [
            "Leaf discoloration.",
            "Possible spots or damaged areas.",
            "Changes in normal leaf appearance."
        ]
        spread = "Disease spread depends on the specific plant pathogen and environmental conditions."

    return {
        "about": (
            f"The AI model identified {name}. "
            f"This is a possible {disease_type.lower()} condition. "
            "The prediction should be confirmed through plant inspection."
        ),
        "causes": causes,
        "symptoms": symptoms,
        "spread": spread,
        "prevention": [
            "Remove severely affected plant parts when appropriate.",
            "Avoid unnecessary water accumulation on leaves.",
            "Maintain proper spacing and air circulation.",
            "Use clean gardening tools.",
            "Monitor nearby plants for symptoms."
        ],
        "treatment": [
            "Identify the exact disease before selecting treatment.",
            "Use only locally approved plant protection products.",
            "Follow the product label and recommended dosage.",
            "Seek advice from an agricultural expert if symptoms continue."
        ],
        "tips": [
            "Check leaves regularly for changes.",
            "Water plants near the soil instead of wetting leaves.",
            "Maintain proper soil drainage.",
            "Keep infected plant material separate.",
            "Take advice from an agricultural specialist when needed."
        ]
    }


# --------------------------------
# HOME PAGE
# --------------------------------

@app.route("/")
def home():
    return render_template("index.html")


# --------------------------------
# UPLOAD PAGE
# --------------------------------

@app.route("/upload")
def upload():
    return render_template("upload.html")


# --------------------------------
# OTHER PAGES
# --------------------------------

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


# --------------------------------
# DISEASE PREDICTION
# --------------------------------

@app.route("/predict", methods=["POST"])
def predict():

    file = request.files.get("leaf_image")

    if not file or file.filename == "":
        return "Please select a leaf image.", 400

    image = None

    try:
        image = Image.open(file.stream).convert("RGB")

        image = image.resize((224, 224))

        image_array = np.array(image, dtype=np.float32) / 255.0

        image_array = np.expand_dims(image_array, axis=0)

        prediction = model.predict(image_array, verbose=0)

        predicted_class = int(np.argmax(prediction[0]))

        raw_class_name = class_names[predicted_class]

        disease_name = (
            raw_class_name
            .replace("___", " - ")
            .replace("_", " ")
        )

        confidence = round(
            float(prediction[0][predicted_class]) * 100,
            2
        )

        disease_info = get_disease_info(raw_class_name)

        return render_template(
            "result.html",
            disease_name=disease_name,
            disease_info=disease_info,
            confidence=confidence
        )

    except Exception as e:
        app.logger.exception("Prediction failed")
        return f"""
        <h2>PlantCare AI - Error</h2>
        <p>Unable to process the leaf image.</p>
        <pre>{str(e)}</pre>
        """, 500


# --------------------------------
# RUN APPLICATION
# --------------------------------

if __name__ == "__main__":
    app.run(debug=True)
