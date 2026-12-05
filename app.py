from flask import Flask, render_template, request
import tensorflow as tf
import numpy as np
from PIL import Image
import os
import json
import uuid
import base64
from werkzeug.utils import secure_filename

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "plant_leaf_disease_model.keras")
UPLOAD_FOLDER = "/tmp/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

model = tf.keras.models.load_model(MODEL_PATH)

with open(os.path.join(BASE_DIR, "class_names.json"), "r") as f:
    class_names = json.load(f)


# ----------------------------------
# DISEASE INFORMATION PROFILES
# ----------------------------------

DISEASE_PROFILES = {

    "healthy": {
        "about": "The plant appears healthy based on the detected leaf class. Continue regular care and monitor the plant for any changes.",
        "causes": [
            "No specific disease was identified in this leaf image.",
            "Healthy growth depends on suitable sunlight, water, soil and nutrition."
        ],
        "symptoms": [
            "Leaves generally maintain their normal colour and appearance.",
            "No clear disease symptoms were identified by the model."
        ],
        "spread": "A healthy plant does not spread a disease. Continue monitoring nearby plants for unusual symptoms.",
        "prevention": [
            "Use clean planting materials.",
            "Avoid excessive watering.",
            "Provide suitable sunlight and air circulation.",
            "Inspect leaves regularly."
        ],
        "treatment": [
            "No disease treatment is indicated by this prediction.",
            "Use compost or balanced fertilizer according to soil-test results and crop requirements.",
            "Avoid unnecessary pesticide applications."
        ],
        "tips": [
            "Remove dead or damaged leaves when appropriate.",
            "Keep the growing area clean.",
            "Water according to the crop's needs."
        ]
    },

    "apple_scab": {
        "about": "Apple scab is a fungal disease caused by Venturia inaequalis. It affects apple leaves and fruits.",
        "causes": [
            "Fungal infection by Venturia inaequalis.",
            "Wet leaves and rainy weather.",
            "Poor air circulation around trees."
        ],
        "symptoms": [
            "Olive-green or dark spots on leaves.",
            "Dark scabby patches on fruits.",
            "Severely affected leaves may turn yellow and fall."
        ],
        "spread": "Spores spread mainly through wind and rain splash. Apple trees are the main host.",
        "prevention": [
            "Remove fallen infected leaves.",
            "Prune trees to improve air circulation.",
            "Avoid overhead irrigation where possible.",
            "Use resistant varieties when available."
        ],
        "treatment": [
            "Use locally approved apple-scab fungicides only when recommended by an agricultural expert.",
            "Follow the product label and harvest waiting period.",
            "Maintain balanced nutrition; fertilizer does not cure fungal infection."
        ],
        "tips": [
            "Inspect new leaves regularly.",
            "Keep fallen leaves away from the orchard floor.",
            "Follow local agricultural advisories."
        ]
    },

    "apple_black_rot": {
        "about": "Apple black rot is a fungal disease caused by Botryosphaeria obtusa. It can affect fruits, leaves and branches.",
        "causes": [
            "Fungal infection.",
            "Dead branches and infected plant material.",
            "Warm and wet conditions."
        ],
        "symptoms": [
            "Circular leaf spots.",
            "Dark, rotting areas on fruits.",
            "Cankers on branches."
        ],
        "spread": "Fungal spores spread through rain splash and wind from infected plant material. Apple trees are affected.",
        "prevention": [
            "Remove mummified fruits.",
            "Prune dead and infected branches.",
            "Disinfect pruning tools between plants.",
            "Maintain good orchard sanitation."
        ],
        "treatment": [
            "Remove infected plant parts.",
            "Use only locally approved fungicides when recommended.",
            "Maintain balanced soil nutrition."
        ],
        "tips": [
            "Inspect branches and fruits regularly.",
            "Do not leave infected fruits on trees or on the ground."
        ]
    },

    "cedar_rust": {
        "about": "Cedar apple rust is a fungal disease caused by Gymnosporangium species. It affects apple trees and requires certain juniper or cedar plants to complete its life cycle.",
        "causes": [
            "Fungal spores from infected alternate host plants.",
            "Wet spring weather."
        ],
        "symptoms": [
            "Bright yellow-orange spots on apple leaves.",
            "Orange structures may appear on the underside of leaves.",
            "Severe infection may cause early leaf fall."
        ],
        "spread": "The fungus alternates between apple and certain juniper or cedar hosts. It does not spread to people.",
        "prevention": [
            "Choose resistant apple varieties where possible.",
            "Remove nearby infected alternate hosts only where practical and appropriate.",
            "Monitor leaves during wet weather."
        ],
        "treatment": [
            "Use locally recommended fungicides at the appropriate crop stage.",
            "Fertilize according to soil-test results."
        ],
        "tips": [
            "Inspect both upper and lower leaf surfaces.",
            "Seek local orchard advice if infection is severe."
        ]
    },

    "powdery_mildew": {
        "about": "Powdery mildew is a fungal disease that produces a white powder-like growth on leaves and other plant parts.",
        "causes": [
            "Powdery mildew fungi.",
            "High humidity and crowded plant growth.",
            "Poor air circulation."
        ],
        "symptoms": [
            "White powdery patches on leaves.",
            "Leaf curling or distortion.",
            "Yellowing and reduced plant growth."
        ],
        "spread": "Fungal spores travel through air to susceptible plants. The affected host range depends on the fungus species.",
        "prevention": [
            "Provide good spacing between plants.",
            "Remove heavily infected leaves.",
            "Avoid excessive nitrogen fertilizer.",
            "Improve air circulation."
        ],
        "treatment": [
            "Use a locally approved powdery mildew treatment if necessary.",
            "Sulfur or other fungicides may be suitable for some crops, but check crop-specific labels and temperature restrictions.",
            "Do not use fertilizer as a substitute for disease control."
        ],
        "tips": [
            "Check new leaves regularly.",
            "Avoid handling healthy plants after touching infected leaves without cleaning hands or tools."
        ]
    },

    "corn_gray_leaf_spot": {
        "about": "Gray leaf spot is a fungal disease of corn commonly associated with Cercospora species.",
        "causes": [
            "Fungal infection.",
            "Warm, humid weather.",
            "Crop residue containing the fungus."
        ],
        "symptoms": [
            "Long rectangular lesions between leaf veins.",
            "Gray or tan patches on leaves.",
            "Severe infection can reduce photosynthesis and yield."
        ],
        "spread": "Spores spread by wind and rain from infected corn residue to corn plants.",
        "prevention": [
            "Rotate crops where practical.",
            "Manage infected crop residue.",
            "Use resistant or tolerant corn varieties.",
            "Maintain suitable plant spacing."
        ],
        "treatment": [
            "Use fungicides only when locally recommended and economically justified.",
            "Follow label instructions.",
            "Maintain balanced crop nutrition."
        ],
        "tips": [
            "Inspect lower leaves first.",
            "Monitor the crop during humid weather."
        ]
    },

    "corn_common_rust": {
        "about": "Common rust of corn is a fungal disease caused by Puccinia sorghi.",
        "causes": [
            "Infection by rust spores.",
            "Cool to moderate temperatures and high humidity."
        ],
        "symptoms": [
            "Small reddish-brown raised pustules on leaves.",
            "Pustules may appear on both leaf surfaces.",
            "Severe infection can cause leaf drying."
        ],
        "spread": "Rust spores travel through the air and infect susceptible corn plants.",
        "prevention": [
            "Grow resistant corn hybrids.",
            "Monitor crops regularly.",
            "Maintain good crop health."
        ],
        "treatment": [
            "Use crop-approved fungicides only if recommended by local agricultural experts.",
            "Maintain balanced fertilizer application."
        ],
        "tips": [
            "Check leaves for rust-coloured pustules.",
            "Do not apply unnecessary pesticide sprays."
        ]
    },

    "corn_northern_leaf_blight": {
        "about": "Northern corn leaf blight is a fungal disease caused by Exserohilum turcicum.",
        "causes": [
            "Fungal infection.",
            "Extended leaf wetness.",
            "Warm, humid conditions."
        ],
        "symptoms": [
            "Long cigar-shaped gray-green lesions.",
            "Lesions turn tan or brown as they mature.",
            "Severe infection damages large areas of leaves."
        ],
        "spread": "Spores spread by wind and rain from infected corn residue to other corn plants.",
        "prevention": [
            "Use resistant hybrids.",
            "Rotate crops.",
            "Manage infected crop residues.",
            "Avoid overcrowding."
        ],
        "treatment": [
            "Consider locally approved fungicides when recommended.",
            "Follow the product label.",
            "Maintain balanced crop nutrition."
        ],
        "tips": [
            "Inspect leaves during humid weather.",
            "Monitor disease development before making treatment decisions."
        ]
    },

    "grape_black_rot": {
        "about": "Grape black rot is a fungal disease caused by Guignardia bidwellii. It can seriously affect grape leaves and berries.",
        "causes": [
            "Fungal infection.",
            "Warm and wet weather.",
            "Infected berries and plant debris."
        ],
        "symptoms": [
            "Brown circular spots on leaves.",
            "Dark, shrivelled berries.",
            "Black fruiting structures may appear on infected tissues."
        ],
        "spread": "Spores spread through rain splash and wind from infected grape material.",
        "prevention": [
            "Remove infected and dried berries.",
            "Prune vines for good air circulation.",
            "Remove infected plant debris.",
            "Avoid prolonged leaf wetness."
        ],
        "treatment": [
            "Use grape-approved fungicides according to local recommendations.",
            "Follow the label and pre-harvest interval.",
            "Maintain balanced nutrition."
        ],
        "tips": [
            "Inspect grape clusters regularly.",
            "Remove infected berries promptly."
        ]
    },

    "grape_esca": {
        "about": "Esca, also called black measles, is a complex grapevine trunk disease associated with several fungi.",
        "causes": [
            "Fungal infection within grapevine wood.",
            "Wounds and pruning injuries can provide entry points.",
            "Infected planting material."
        ],
        "symptoms": [
            "Tiger-stripe patterns on leaves.",
            "Dark spots on berries in some cases.",
            "Declining shoots or sudden vine collapse."
        ],
        "spread": "Disease-associated fungi can spread through infected planting material and spores entering pruning wounds.",
        "prevention": [
            "Use healthy planting material.",
            "Avoid large pruning wounds where possible.",
            "Prune during suitable dry weather.",
            "Remove severely affected wood according to local advice."
        ],
        "treatment": [
            "There is no simple fertilizer cure for Esca.",
            "Manage affected vines with guidance from a grape specialist.",
            "Maintain balanced soil nutrition."
        ],
        "tips": [
            "Inspect trunks and leaves regularly.",
            "Disinfect pruning tools."
        ]
    },

    "grape_leaf_blight": {
        "about": "Grape leaf blight, also called Isariopsis leaf spot, is a fungal leaf disease.",
        "causes": [
            "Fungal infection.",
            "Wet foliage and humid conditions.",
            "Infected fallen leaves."
        ],
        "symptoms": [
            "Brown or dark leaf spots.",
            "Spots may enlarge and join together.",
            "Affected leaves may dry and fall."
        ],
        "spread": "Spores spread mainly through rain splash from infected leaves and plant debris.",
        "prevention": [
            "Remove fallen infected leaves.",
            "Improve vine air circulation.",
            "Avoid unnecessary overhead watering."
        ],
        "treatment": [
            "Use locally approved grape fungicides when recommended.",
            "Follow label instructions.",
            "Maintain balanced vine nutrition."
        ],
        "tips": [
            "Check older leaves regularly.",
            "Keep the vineyard clean."
        ]
    },

    "citrus_greening": {
        "about": "Citrus greening, also known as Huanglongbing or HLB, is a serious bacterial disease associated with Candidatus Liberibacter species.",
        "causes": [
            "Infection by the HLB-associated bacteria.",
            "Infected planting material.",
            "Asian citrus psyllid insect transmission."
        ],
        "symptoms": [
            "Blotchy yellowing of leaves.",
            "Uneven yellow patterns on leaf veins.",
            "Small, misshapen or bitter fruits.",
            "Branch decline."
        ],
        "spread": "The disease spreads through infected grafting material and infected Asian citrus psyllid insects to citrus plants.",
        "prevention": [
            "Use certified disease-free planting material.",
            "Monitor and manage citrus psyllids.",
            "Remove confirmed infected trees according to local agricultural guidance.",
            "Do not move infected plant material."
        ],
        "treatment": [
            "There is no reliable cure for an infected citrus tree.",
            "Manage psyllid vectors using locally approved methods.",
            "Balanced nutrition may support tree health but cannot cure HLB."
        ],
        "tips": [
            "Get suspicious trees checked by a citrus specialist.",
            "Inspect new shoots for psyllids.",
            "Follow local quarantine and extension advice."
        ]
    },

    "bacterial_spot": {
        "about": "Bacterial spot is a plant disease caused by bacterial pathogens. Different bacterial species affect different crops.",
        "causes": [
            "Bacterial infection.",
            "Rain splash and prolonged leaf wetness.",
            "Infected seeds or planting material in some crops."
        ],
        "symptoms": [
            "Small dark or water-soaked leaf spots.",
            "Yellow areas around some spots.",
            "Leaf damage and fruit blemishes in susceptible crops."
        ],
        "spread": "Bacteria can spread through rain splash, contaminated tools and infected planting material. The host range depends on the crop and bacterial species.",
        "prevention": [
            "Use clean seeds and planting material.",
            "Avoid working among wet plants.",
            "Clean tools between plants.",
            "Remove badly infected plant debris."
        ],
        "treatment": [
            "There is no universal cure for bacterial spot.",
            "Use only crop-approved bactericide measures when recommended locally.",
            "Copper-based products may be used in some crops, but resistance and crop safety must be considered.",
            "Balanced fertilizer supports growth but does not kill bacteria."
        ],
        "tips": [
            "Avoid overhead watering.",
            "Seek crop-specific advice before spraying."
        ]
    },

    "potato_early_blight": {
        "about": "Potato early blight is a fungal disease commonly caused by Alternaria solani.",
        "causes": [
            "Fungal infection.",
            "Warm weather and leaf wetness.",
            "Plant stress and infected crop debris."
        ],
        "symptoms": [
            "Brown spots with concentric rings.",
            "Yellowing around affected areas.",
            "Older leaves are often affected first."
        ],
        "spread": "Spores spread through wind and rain splash from infected potato and related crop debris.",
        "prevention": [
            "Use healthy seed potatoes.",
            "Rotate crops.",
            "Remove infected crop debris.",
            "Avoid plant stress with suitable irrigation."
        ],
        "treatment": [
            "Use locally approved early-blight fungicides when recommended.",
            "Follow label instructions and harvest intervals.",
            "Maintain balanced nitrogen and potassium nutrition based on soil tests."
        ],
        "tips": [
            "Inspect older leaves regularly.",
            "Avoid continuous potato cropping in the same field."
        ]
    },

    "potato_late_blight": {
        "about": "Potato late blight is a destructive disease caused by the oomycete Phytophthora infestans.",
        "causes": [
            "Infection by Phytophthora infestans.",
            "Cool, humid weather.",
            "Prolonged leaf wetness."
        ],
        "symptoms": [
            "Water-soaked dark patches on leaves.",
            "White growth may appear on the underside of leaves in humid conditions.",
            "Brown or rotting areas on tubers."
        ],
        "spread": "Spores spread through wind, rain splash and infected potato tubers. Tomato plants can also be affected.",
        "prevention": [
            "Use certified healthy seed potatoes.",
            "Remove volunteer potato plants and infected debris.",
            "Avoid overhead irrigation.",
            "Monitor weather and local disease alerts."
        ],
        "treatment": [
            "Act quickly and seek local agricultural advice.",
            "Use locally approved late-blight fungicides as directed.",
            "Remove infected plant material safely.",
            "Fertilizer cannot cure late blight."
        ],
        "tips": [
            "Inspect the crop frequently during wet weather.",
            "Do not store visibly infected tubers with healthy tubers."
        ]
    },

    "peach_bacterial_spot": {
        "about": "Peach bacterial spot is caused by Xanthomonas arboricola pv. pruni.",
        "causes": [
            "Bacterial infection.",
            "Rain, wind and wet foliage.",
            "Susceptible peach varieties."
        ],
        "symptoms": [
            "Small dark spots on leaves.",
            "Yellowing and premature leaf fall.",
            "Dark spots or cracking on fruits."
        ],
        "spread": "Bacteria spread through rain splash and infected plant material, mainly affecting susceptible stone-fruit hosts.",
        "prevention": [
            "Choose less susceptible varieties.",
            "Avoid overhead irrigation.",
            "Maintain good orchard air circulation.",
            "Use healthy nursery plants."
        ],
        "treatment": [
            "Follow local peach bacterial-spot recommendations.",
            "Copper products are not always effective and must only be used when approved.",
            "Maintain balanced soil nutrition."
        ],
        "tips": [
            "Inspect leaves and fruits.",
            "Remove badly affected debris."
        ]
    },

    "strawberry_leaf_scorch": {
        "about": "Strawberry leaf scorch is a fungal disease caused by Diplocarpon earlianum.",
        "causes": [
            "Fungal infection.",
            "Wet leaves and humid conditions.",
            "Infected plant debris."
        ],
        "symptoms": [
            "Small purple or dark red spots.",
            "Spots may merge and make leaves look scorched.",
            "Severe infection can reduce plant vigour."
        ],
        "spread": "Spores spread through rain splash and infected leaves to strawberry plants.",
        "prevention": [
            "Remove infected old leaves.",
            "Provide good spacing and air circulation.",
            "Use healthy strawberry planting material.",
            "Avoid prolonged leaf wetness."
        ],
        "treatment": [
            "Use strawberry-approved fungicides only when locally recommended.",
            "Follow the label and harvest interval.",
            "Maintain balanced nutrition."
        ],
        "tips": [
            "Check older leaves regularly.",
            "Keep strawberry beds clean."
        ]
    },

    "tomato_early_blight": {
        "about": "Tomato early blight is a fungal disease commonly caused by Alternaria solani.",
        "causes": [
            "Fungal infection.",
            "Warm and humid conditions.",
            "Infected crop debris and plant stress."
        ],
        "symptoms": [
            "Brown leaf spots with target-like rings.",
            "Yellowing around spots.",
            "Older leaves are often affected first."
        ],
        "spread": "Spores spread through wind, rain splash and infected plant debris. Other susceptible Solanaceae crops may also be affected.",
        "prevention": [
            "Rotate crops.",
            "Remove infected leaves and crop debris.",
            "Water near the soil rather than over leaves.",
            "Provide good plant spacing."
        ],
        "treatment": [
            "Use locally approved tomato early-blight fungicides when recommended.",
            "Follow product labels and harvest waiting periods.",
            "Maintain balanced fertilizer application."
        ],
        "tips": [
            "Inspect lower leaves regularly.",
            "Avoid continuous tomato cropping in the same place."
        ]
    },

    "tomato_late_blight": {
        "about": "Tomato late blight is a serious disease caused by Phytophthora infestans. It can rapidly damage tomato leaves, stems and fruits during favourable weather.",
        "causes": [
            "Infection by Phytophthora infestans.",
            "Cool or mild temperatures with high humidity.",
            "Long periods of leaf wetness and rainfall."
        ],
        "symptoms": [
            "Irregular dark green or brown water-soaked leaf patches.",
            "White fungal-like growth may appear on the underside of leaves in humid weather.",
            "Dark lesions may develop on stems.",
            "Fruits may develop firm, brown, rotting patches."
        ],
        "spread": "Spores spread through wind, rain splash and infected tomato or potato plants. Potato plants can also be affected.",
        "prevention": [
            "Remove infected leaves and plants carefully.",
            "Avoid overhead watering.",
            "Provide good spacing and air circulation.",
            "Do not leave infected potato or tomato debris in the field.",
            "Monitor local late-blight warnings."
        ],
        "treatment": [
            "Late blight needs prompt disease-specific management.",
            "Use only locally approved late-blight products recommended by agricultural experts.",
            "Follow label rates, safety precautions and harvest waiting periods.",
            "Balanced fertilizer can support plant growth but cannot cure the infection."
        ],
        "tips": [
            "Inspect leaves and stems frequently during rainy weather.",
            "Separate infected plant material from healthy plants.",
            "Get expert advice if the disease spreads quickly."
        ]
    },

    "tomato_leaf_mold": {
        "about": "Tomato leaf mold is a fungal disease caused by Passalora fulva, formerly known as Cladosporium fulvum.",
        "causes": [
            "Fungal infection.",
            "High humidity and poor ventilation.",
            "Wet foliage in protected cultivation."
        ],
        "symptoms": [
            "Pale green or yellow patches on upper leaf surfaces.",
            "Olive-green or grayish fungal growth on lower leaf surfaces.",
            "Leaves may curl, dry and fall."
        ],
        "spread": "Spores spread through air, water splash and contaminated plant material, especially in humid tomato-growing conditions.",
        "prevention": [
            "Improve ventilation.",
            "Reduce humidity where possible.",
            "Avoid wetting leaves during irrigation.",
            "Remove infected leaves.",
            "Use resistant varieties when available."
        ],
        "treatment": [
            "Use tomato-approved fungicides only when recommended locally.",
            "Follow label directions.",
            "Maintain balanced nutrition."
        ],
        "tips": [
            "Check the underside of leaves.",
            "Keep greenhouse or growing areas well ventilated."
        ]
    },

    "tomato_septoria": {
        "about": "Septoria leaf spot is a fungal disease caused by Septoria lycopersici.",
        "causes": [
            "Fungal infection.",
            "Wet weather and rain splash.",
            "Infected tomato debris."
        ],
        "symptoms": [
            "Small circular spots with gray or tan centres.",
            "Dark borders around leaf spots.",
            "Tiny black dots may be visible inside spots.",
            "Older leaves often become affected first."
        ],
        "spread": "Spores spread through rain splash, irrigation water and infected plant debris to tomato plants.",
        "prevention": [
            "Remove infected lower leaves.",
            "Rotate crops.",
            "Avoid overhead irrigation.",
            "Remove crop debris after harvest.",
            "Provide good plant spacing."
        ],
        "treatment": [
            "Use locally approved Septoria management products when recommended.",
            "Follow label instructions and harvest intervals.",
            "Maintain balanced plant nutrition."
        ],
        "tips": [
            "Inspect lower leaves frequently.",
            "Do not compost severely infected debris unless the composting process is suitable."
        ]
    },

    "tomato_spider_mites": {
        "about": "Two-spotted spider mites are tiny sap-feeding pests, not a fungal or bacterial disease.",
        "causes": [
            "Infestation by two-spotted spider mites.",
            "Hot, dry conditions can encourage rapid population growth.",
            "Dusty and water-stressed plants may be more vulnerable."
        ],
        "symptoms": [
            "Tiny pale dots on leaves.",
            "Yellow or bronze leaf colouring.",
            "Fine webbing on the undersides of leaves in heavier infestations.",
            "Leaves may dry and fall."
        ],
        "spread": "Mites move between nearby plants through contact, wind and movement of infested plant material. They can affect many plant species.",
        "prevention": [
            "Inspect the undersides of leaves.",
            "Reduce dust around plants.",
            "Avoid water stress.",
            "Protect beneficial predatory insects."
        ],
        "treatment": [
            "For small infestations, wash leaf undersides with water where suitable.",
            "Use locally approved insecticidal soap or miticide if needed.",
            "Check product labels for tomato use and repeat applications only as directed.",
            "Fertilizer does not kill spider mites."
        ],
        "tips": [
            "Check leaves with a magnifying glass.",
            "Avoid unnecessary broad-spectrum insecticides that can kill beneficial predators."
        ]
    },

    "tomato_target_spot": {
        "about": "Tomato target spot is a fungal disease caused by Corynespora cassiicola.",
        "causes": [
            "Fungal infection.",
            "Warm, humid conditions.",
            "Extended leaf wetness."
        ],
        "symptoms": [
            "Brown circular leaf spots.",
            "Concentric rings may create a target-like appearance.",
            "Spots can also appear on stems and fruits."
        ],
        "spread": "Spores spread through wind, rain splash and infected plant debris. Several crop species can host the fungus.",
        "prevention": [
            "Remove infected leaves and crop debris.",
            "Improve air circulation.",
            "Avoid overhead irrigation.",
            "Rotate crops where practical."
        ],
        "treatment": [
            "Use locally approved target-spot fungicides when recommended.",
            "Follow the product label.",
            "Maintain balanced crop nutrition."
        ],
        "tips": [
            "Inspect leaves and fruits regularly.",
            "Avoid unnecessary leaf wetness."
        ]
    },

    "tomato_mosaic": {
        "about": "Tomato mosaic disease is caused by Tomato mosaic virus (ToMV), a plant virus.",
        "causes": [
            "Infection by Tomato mosaic virus.",
            "Contaminated hands, tools and plant material.",
            "Infected seeds in some cases."
        ],
        "symptoms": [
            "Light and dark green mosaic patterns on leaves.",
            "Leaf distortion or narrowing.",
            "Stunted growth.",
            "Uneven fruit development in some plants."
        ],
        "spread": "The virus spreads mainly through mechanical contact, contaminated tools, hands and infected planting material. It affects susceptible plants, not people.",
        "prevention": [
            "Use virus-free seeds and seedlings.",
            "Wash hands before handling plants.",
            "Clean and disinfect tools.",
            "Remove confirmed infected plants carefully.",
            "Avoid tobacco contamination when handling plants."
        ],
        "treatment": [
            "There is no chemical cure for an infected plant virus.",
            "Remove confirmed infected plants to reduce further spread.",
            "Use resistant varieties where available.",
            "Fertilizer cannot cure viral infection."
        ],
        "tips": [
            "Do not reuse contaminated tools without cleaning.",
            "Buy healthy seedlings from trusted sources."
        ]
    },

    "tomato_yellow_leaf_curl": {
        "about": "Tomato yellow leaf curl disease is caused by Tomato yellow leaf curl virus (TYLCV) and related begomoviruses.",
        "causes": [
            "Infection by a tomato yellow leaf curl virus.",
            "Transmission by whiteflies, especially Bemisia tabaci.",
            "Infected seedlings and nearby host plants."
        ],
        "symptoms": [
            "Upward curling of leaves.",
            "Yellowing along leaf margins.",
            "Small leaves and shortened shoots.",
            "Stunted growth and reduced fruit production."
        ],
        "spread": "Whiteflies acquire the virus from infected plants and transmit it to other susceptible plants, especially tomato.",
        "prevention": [
            "Use healthy seedlings.",
            "Monitor whitefly populations.",
            "Use suitable insect-proof nets where practical.",
            "Remove confirmed infected plants.",
            "Manage weeds that may host whiteflies and viruses."
        ],
        "treatment": [
            "There is no direct chemical cure for an infected plant.",
            "Manage whiteflies using locally approved integrated pest management methods.",
            "Use resistant tomato varieties where available.",
            "Balanced fertilizer cannot cure the virus."
        ],
        "tips": [
            "Inspect the undersides of leaves for whiteflies.",
            "Seek local agricultural advice if many plants show symptoms."
        ]
    }
}


# ----------------------------------
# MAP ALL 38 MODEL CLASSES
# ----------------------------------

CLASS_PROFILE = {
    "Apple___Apple_scab": "apple_scab",
    "Apple___Black_rot": "apple_black_rot",
    "Apple___Cedar_apple_rust": "cedar_rust",
    "Apple___healthy": "healthy",

    "Blueberry___healthy": "healthy",

    "Cherry___healthy": "healthy",
    "Cherry___Powdery_mildew": "powdery_mildew",

    "Corn___Cercospora_leaf_spot Gray_leaf_spot": "corn_gray_leaf_spot",
    "Corn___Common_rust": "corn_common_rust",
    "Corn___healthy": "healthy",
    "Corn___Northern_Leaf_Blight": "corn_northern_leaf_blight",

    "Grape___Black_rot": "grape_black_rot",
    "Grape___Esca_(Black_Measles)": "grape_esca",
    "Grape___healthy": "healthy",
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)": "grape_leaf_blight",

    "Orange___Haunglongbing_(Citrus_greening)": "citrus_greening",

    "Peach___Bacterial_spot": "peach_bacterial_spot",
    "Peach___healthy": "healthy",

    "Pepper,_bell___Bacterial_spot": "bacterial_spot",
    "Pepper,_bell___healthy": "healthy",

    "Potato___Early_blight": "potato_early_blight",
    "Potato___healthy": "healthy",
    "Potato___Late_blight": "potato_late_blight",

    "Raspberry___healthy": "healthy",
    "Soybean___healthy": "healthy",

    "Squash___Powdery_mildew": "powdery_mildew",

    "Strawberry___healthy": "healthy",
    "Strawberry___Leaf_scorch": "strawberry_leaf_scorch",

    "Tomato___Bacterial_spot": "bacterial_spot",
    "Tomato___Early_blight": "tomato_early_blight",
    "Tomato___healthy": "healthy",
    "Tomato___Late_blight": "tomato_late_blight",
    "Tomato___Leaf_Mold": "tomato_leaf_mold",
    "Tomato___Septoria_leaf_spot": "tomato_septoria",
    "Tomato___Spider_mites Two-spotted_spider_mite": "tomato_spider_mites",
    "Tomato___Target_Spot": "tomato_target_spot",
    "Tomato___Tomato_mosaic_virus": "tomato_mosaic",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": "tomato_yellow_leaf_curl"
}


# ----------------------------------
# WEBSITE ROUTES
# ----------------------------------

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


# ----------------------------------
# AI DISEASE PREDICTION
# ----------------------------------

@app.route("/predict", methods=["POST"])
def predict():

    file = request.files.get("leaf_image")

    if not file or file.filename == "":
        return "Please select a leaf image."

    filename = secure_filename(file.filename)

    if not filename:
        return "Invalid file name."

    unique_filename = str(uuid.uuid4()) + "_" + filename
    image_path = os.path.join(UPLOAD_FOLDER, unique_filename)

    try:
        file.save(image_path)

        original_image = Image.open(image_path).convert("RGB")

        # Save image for displaying in result page
        from io import BytesIO

        buffer = BytesIO()
        original_image.save(buffer, format="JPEG")

        image_data = base64.b64encode(
            buffer.getvalue()
        ).decode("utf-8")

        # Prepare image for AI prediction
        image = original_image.resize((224, 224))

        image_array = np.array(image) / 255.0
        image_array = np.expand_dims(image_array, axis=0)

        prediction = model.predict(image_array, verbose=0)

        predicted_class = int(np.argmax(prediction))

        raw_class_name = class_names[predicted_class]

        disease_name = (
            raw_class_name
            .replace("___", " - ")
            .replace("_", " ")
        )

        confidence = round(
            float(prediction[0][predicted_class]) * 100, 2
        )

        # Top 5 predictions for charts
        top_indices = np.argsort(prediction[0])[-5:][::-1]

        chart_labels = [
            class_names[int(i)]
            .replace("___", " - ")
            .replace("_", " ")
            for i in top_indices
        ]

        chart_values = [
            round(float(prediction[0][int(i)]) * 100, 2)
            for i in top_indices
        ]

        profile_key = CLASS_PROFILE.get(
            raw_class_name, "healthy"
        )

        disease_info = DISEASE_PROFILES[profile_key]

        return f"""
<!DOCTYPE html>
<html>
<head>
    <title>PlantCare AI Test</title>
</head>
<body style="background:#edf5ed; text-align:center; padding:50px; font-family:Arial;">
    <h1 style="color:green;">🌿 PlantCare AI</h1>
    <h2>Prediction Successful!</h2>
    <h2>{disease_name}</h2>
    <h3>Confidence: {confidence}%</h3>
    <p>Your AI model is working.</p>
    <a href="/upload">Analyze Another Leaf</a>
</body>
</html>
"""
    except Exception as e:
        import traceback
        traceback.print_exc()
        return f"""
        <h2>PlantCare AI - Error</h2>
        <p>Something went wrong while displaying the result.</p>
        <pre>{e}</pre>
        """, 500

    finally:
        if os.path.exists(image_path):
            os.remove(image_path)


if __name__ == "__main__":
    app.run(debug=True)
