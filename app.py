from flask import Flask, render_template, request
import os
import json
import numpy as np
import pandas as pd
import webbrowser 
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
app = Flask(__name__)
# CONFIG
UPLOAD_FOLDER = "static/uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
IMG_SIZE = (224, 224)
# LOAD MODEL
model = load_model("model/food_model.keras")
with open("model/class_names.json", "r") as f:
    class_names = json.load(f)
nutrition_df = pd.read_csv("food_names_nutrition.csv")
recipes_df = pd.read_csv("recipes.csv")
# ROUTES
@app.route("/")
def index():
    return render_template("index.html")
@app.route("/upload")
def upload():
    return render_template("upload.html")
@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return "No image uploaded"
    file = request.files["image"]
    if file.filename == "":
        return "No file selected"
    filepath = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
    file.save(filepath)
    # IMAGE PREPROCESS
    img = image.load_img(filepath, target_size=IMG_SIZE)
    img = image.img_to_array(img)
    img = img / 255.0
    img = np.expand_dims(img, axis=0)
    # PREDICT
    pred = model.predict(img)
    index = int(np.argmax(pred))
    confidence = round(float(pred[0][index]) * 100, 2)
    food_name = class_names[str(index)]
    # NUTRITION
    nutrition_row = nutrition_df[
        nutrition_df["Food_Name"].str.lower() == food_name.lower()]
    nutrition = nutrition_row.iloc[0].to_dict() if not nutrition_row.empty else {}
    # RECIPE
    recipe_row = recipes_df[
        recipes_df["Food_Name"].str.lower() == food_name.lower()]
    recipe = recipe_row.iloc[0].to_dict() if not recipe_row.empty else {}
    return render_template(
        "result.html",
        image_path="/static/uploads/" + file.filename,
        food_name=food_name,
        confidence=confidence,
        nutrition=nutrition,
        recipe=recipe)
# Run App on chrome
if __name__ == "__main__":
    url = "http://127.0.0.1:5000/"
    webbrowser.open_new(url)   
    app.run(debug=True)