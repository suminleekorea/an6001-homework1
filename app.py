import joblib
from flask import Flask, render_template, request

app = Flask(__name__)

# Load pre-trained model
model = joblib.load("dbs.pkl")

@app.route("/", methods=["GET", "POST"])
def index():
    return render_template("index.html")

@app.route("/prediction", methods=["POST"])
def prediction():
    q = float(request.form.get("q"))
    pred = model.predict([[q]])[0][0]
    return render_template("prediction.html", r=round(pred, 2))

if __name__ == "__main__":
    app.run(debug=True)
