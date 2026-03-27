from flask import Flask, render_template, request, jsonify
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

app = Flask(__name__)

# Load cleaned dataset
df = pd.read_csv("cleaned_creditcard.csv")

X = df.drop("Class", axis=1)
y = df["Class"]

# Train model
model = RandomForestClassifier()
model.fit(X, y)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json["data"]
    prediction = model.predict([data])[0]

    if prediction == 1:
        result = "Fraud Transaction"
    else:
        result = "Normal Transaction"

    return jsonify({"result": result})

if __name__ == "__main__":
    app.run(debug=True)