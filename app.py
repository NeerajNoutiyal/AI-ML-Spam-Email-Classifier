import joblib
from flask import Flask, render_template, request

app = Flask(__name__)

# Load model and vectorizer
model = joblib.load("model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    email = request.form["email"]

    data = vectorizer.transform([email])
    prediction = model.predict(data)

    if prediction[0] == 1:
        result = "Spam Email 🚫"
    else:
        result = "Ham Email ✅"

    return render_template("index.html", prediction=result)

if __name__ == "__main__":
    app.run(debug=True)
