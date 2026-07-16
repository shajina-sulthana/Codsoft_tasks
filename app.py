from flask import Flask, render_template, request
import joblib
from src.train import clean_text

app = Flask(__name__)

# load the trained model and vectorizer once when the app starts
model = joblib.load("model/spam_classifier.pkl")
tfidf = joblib.load("model/tfidf_vectorizer.pkl")


@app.route("/", methods=["GET", "POST"])
def home():
    result = None
    message = ""

    if request.method == "POST":
        message = request.form["message"]
        cleaned = clean_text(message)
        vec = tfidf.transform([cleaned])
        prediction = model.predict(vec)[0]
        result = "spam" if prediction == "spam" else "ham"

    return render_template("index.html", result=result, message=message)


if __name__ == "__main__":
    app.run(debug=True)
