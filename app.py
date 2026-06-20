from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

model = joblib.load("heart_model.pkl")

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():

    values = [
        float(request.form["Age"]),
        float(request.form["Sex"]),
        float(request.form["CP"]),
        float(request.form["RTBPS"]),
        float(request.form["Cool"]),
        float(request.form["FBS"]),
        float(request.form["ECG"]),
        float(request.form["Thalachh"]),
        float(request.form["Smoking"]),
        float(request.form["Oldbeck"]),
        float(request.form["SLP"]),
        float(request.form["CivilAviationAuthority"]),
        float(request.form["Thal"])
    ]

    prediction = model.predict([values])[0]

    if prediction == 1:
        result = "يوجد احتمال للإصابة بمرض القلب"
    else:
        result = "لا يوجد احتمال مرتفع للإصابة"

    return render_template("index.html", result=result)

if __name__ == "__main__":
    app.run(debug=True)


