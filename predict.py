import sys
import joblib
from train import clean_text

# load the saved model and vectorizer
model = joblib.load("model/spam_classifier.pkl")
tfidf = joblib.load("model/tfidf_vectorizer.pkl")


def predict_message(text):
    cleaned = clean_text(text)
    vec = tfidf.transform([cleaned])
    result = model.predict(vec)[0]
    return result


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("give me a message to check, like:")
        print('python src/predict.py "you won a free prize"')
        sys.exit()

    text = " ".join(sys.argv[1:])
    result = predict_message(text)

    if result == "spam":
        print("this is SPAM")
    else:
        print("this looks fine (ham)")
