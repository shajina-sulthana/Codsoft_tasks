import re
import string
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report


# basic cleaning function for the messages
def clean_text(msg):
    msg = msg.lower()
    msg = re.sub(r"http\S+", "", msg)  # remove links
    msg = re.sub(r"\d+", "", msg)  # remove numbers
    msg = msg.translate(str.maketrans("", "", string.punctuation))  # remove punctuation
    msg = re.sub(r"\s+", " ", msg).strip()
    return msg


# only run all this when the script is actually executed, not when predict.py imports clean_text from here
if __name__ == "__main__":
    # load the dataset
    df = pd.read_csv("data/spam.csv")
    df.columns = ["label", "message"]
    df = df.dropna()
    df = df.drop_duplicates()

    print("dataset loaded:", df.shape)
    print(df["label"].value_counts())

    df["clean_msg"] = df["message"].apply(clean_text)

    # split into train/test
    X_train, X_test, y_train, y_test = train_test_split(
        df["clean_msg"], df["label"], test_size=0.2, random_state=42
    )

    # turn text into tfidf vectors
    tfidf = TfidfVectorizer(stop_words="english", max_features=3000)
    X_train_vec = tfidf.fit_transform(X_train)
    X_test_vec = tfidf.transform(X_test)

    # going to try 3 different models and see which one does best
    models = {
        "Naive Bayes": MultinomialNB(),
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "SVM": LinearSVC(),
    }

    best_model = None
    best_score = 0
    best_name = ""

    for name, model in models.items():
        model.fit(X_train_vec, y_train)
        pred = model.predict(X_test_vec)

        acc = accuracy_score(y_test, pred)
        prec = precision_score(y_test, pred, pos_label="spam")
        rec = recall_score(y_test, pred, pos_label="spam")
        f1 = f1_score(y_test, pred, pos_label="spam")

        print("\n----", name, "----")
        print("accuracy:", acc)
        print("precision:", prec)
        print("recall:", rec)
        print("f1:", f1)
        print(confusion_matrix(y_test, pred))
        print(classification_report(y_test, pred))

        # keep track of the best one based on f1 score
        if f1 > best_score:
            best_score = f1
            best_model = model
            best_name = name

    print("\nbest model was:", best_name, "with f1 score of", best_score)

    # save the best model and the vectorizer so we can use them later
    joblib.dump(best_model, "model/spam_classifier.pkl")
    joblib.dump(tfidf, "model/tfidf_vectorizer.pkl")
    print("model saved!")
