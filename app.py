from flask import Flask, render_template, request
import tensorflow as tf
import numpy as np
from PIL import Image, UnidentifiedImageError
import os
import json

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
# LOAD AI MODEL
# --------------------------------

model = tf.keras.models.load_model(MODEL_PATH)

with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as file:
    class_names = json.load(file)

if not isinstance(class_names, list):
    raise ValueError("class_names.json must contain a list.")

if len(class_names) != model.output_shape[-1]:
    raise ValueError(
        "Number of class names does not match model output."
    )

# --------------------------------
# DISEASE INFORMATION
# --------------------------------

def get_disease_info(raw_name):

    name = raw_name.replace("___", " - ").replace("_", " ")
    lower_name = raw_name.lower()

    if "healthy" in lower_name:
        return {
            "about": (
                f"{name} indicates that the leaf appears healthy "
                "according to the AI model prediction."
            ),
            "causes": [
                "No specific disease was identified.",
                "The leaf appears healthy in this prediction."
            ],
            "symptoms": [
                "No major disease symptoms were identified.",
                "The leaf appears healthy."
            ],
            "spread": "No disease spread was identified in this prediction.",
            "prevention": [
                "Provide sufficient sunlight.",
                "Water the plant properly.",
                "Maintain healthy soil.",
                "Inspect leaves regularly."
            ],
            "treatment": [
                "No disease treatment is indicated by this prediction.",
                "Continue normal plant care.",
                "Avoid unnecessary pesticide use."
            ],
            "tips": [
                "Check plants regularly.",
                "Remove damaged leaves when necessary.",
                "Maintain proper watering and drainage."
            ]
        }

    # Disease category detection

    if "virus" in lower_name:
        disease_type = "Viral Disease"
        causes = [
            "Infection by a plant virus.",
            "Infected planting material.",
            "Some viruses are transmitted by insect vectors."
        ]
        symptoms = [
            "Yellowing or discoloration of leaves.",
            "Mosaic-like patterns.",
            "Leaf curling or unusual growth."
        ]
        spread = (
            "Some plant viruses spread through insect vectors, "
            "infected planting material, or contaminated tools."
        )

    elif "bacterial" in lower_name:
        disease_type = "Bacterial Disease"
        causes = [
            "Infection by plant-pathogenic bacteria.",
            "Contaminated water or tools.",
            "Warm and wet conditions may encourage infection."
        ]
        symptoms = [
            "Leaf spots.",
            "Yellowing around affected areas.",
            "Water-soaked or damaged leaf tissue."
        ]
        spread = (
            "Bacterial diseases may spread through splashing water, "
            "contaminated tools, and infected plant material."
        )

    elif "mold" in lower_name or "mildew" in lower_name:
        disease_type = "Fungal Disease"
        causes = [
            "Infection by disease-causing fungi.",
            "High humidity.",
            "Poor air circulation and excess moisture."
        ]
        symptoms = [
            "Mold-like growth or patches.",
            "Leaf discoloration.",
            "Yellow or damaged leaf areas."
        ]
        spread = (
            "Fungal infections may spread through spores carried "
            "by wind, water, and infected plant material."
        )

    elif "rust" in lower_name:
        disease_type = "Rust Disease"
        causes = [
            "Infection by rust-causing fungi.",
            "Favorable moisture conditions.",
            "Spread of fungal spores."
        ]
        symptoms = [
            "Rust-colored spots on leaves.",
            "Yellowing around infected areas.",
            "Premature leaf damage."
        ]
        spread = (
            "Rust fungi mainly spread through airborne spores "
            "and favorable environmental conditions."
        )

    elif "blight" in lower_name:
        disease_type = "Blight Disease"
        causes = [
            "Infection by a disease-causing pathogen.",
            "Favorable moisture and temperature conditions.",
            "Infected plant material."
        ]
        symptoms = [
            "Brown or dark patches on leaves.",
            "Yellowing and drying.",
            "Damaged leaf tissue."
        ]
        spread = (
            "Blight may spread through spores, infected plant material, "
            "water, or other pathogen-specific routes."
        )

    elif "scab" in lower_name:
        disease_type = "Scab Disease"
        causes = [
            "Infection by scab-causing pathogens.",
            "Wet weather conditions.",
            "Infected leaves or plant material."
        ]
        symptoms = [
            "Dark or rough spots on leaves.",
            "Discolored leaf areas.",
            "Leaf damage in severe cases."
        ]
        spread = (
            "Scab pathogens can spread through spores "
            "and infected plant material."
        )

    elif "rot" in lower_name:
        disease_type = "Rot Disease"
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
        spread = (
            "The spread depends on the pathogen and may involve "
            "spores, water, or infected plant material."
        )

    else:
        disease_type = "Plant Disease"
        causes = [
            "A disease condition was identified by the AI model.",
            "Environmental conditions may influence disease development.",
            "Further plant inspection is recommended."
        ]
        symptoms = [
            "Leaf discoloration.",
            "Possible spots or damaged areas.",
            "Changes in normal leaf appearance."
        ]
        spread = (
            "Disease spread depends on the specific pathogen "
            "and environmental conditions."
        )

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
            "Consult an agricultural specialist when needed."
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

    if file is None or file.filename == "":
        return "Please select a leaf image.", 400

    try:
        # Read and prepare uploaded image
        image = Image.open(file.stream).convert("RGB")
        image = image.resize((224, 224))

        image_array = np.asarray(
            image,
            dtype=np.float32
        ) / 255.0

        image_array = np.expand_dims(image_array, axis=0)

        # AI prediction
        prediction = model.predict(
            image_array,
            verbose=0
        )

        if prediction.ndim != 2 or prediction.shape[1] != len(class_names):
            raise ValueError("Unexpected AI model output shape.")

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

        # Get disease information
        disease_info = get_disease_info(raw_class_name)

        # Display result page
        return render_template(
            "result.html",
            disease_name=disease_name,
            disease_info=disease_info,
            confidence=confidence
        )

    except UnidentifiedImageError:
        return "Invalid image. Please upload a valid leaf image.", 400

    except Exception:
        app.logger.exception("Prediction failed")
        return (
            "Unable to process the image. Please try again.",
            500
        )


# --------------------------------
# RUN APPLICATION
# --------------------------------

if __name__ == "__main__":
    app.run(debug=True)
