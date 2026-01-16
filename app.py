from flask import Flask, render_template, request
import pickle
import numpy as np
import os

app = Flask(__name__)

MODEL_PATH = os.path.join("model", "titanic_survival_model.pkl")

with open(MODEL_PATH, "rb") as f:
    model, scaler = pickle.load(f)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        pclass = int(request.form["pclass"])
        sex = int(request.form["sex"])        # 0 = female, 1 = male
        age = float(request.form["age"])
        fare = float(request.form["fare"])
        embarked = int(request.form["embarked"])  # S=0, C=1, Q=2

        features = [[pclass, sex, age, fare, embarked]]
        features_scaled = scaler.transform(features)

        prediction = model.predict(features_scaled)

        result = "Survived" if prediction[0] == 1 else "Did Not Survive"

        return render_template(
            "index.html",
            prediction_text=f"Prediction Result: {result}"
        )

    except:
        return render_template(
            "index.html",
            prediction_text="Error: Please enter valid values."
        )

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
