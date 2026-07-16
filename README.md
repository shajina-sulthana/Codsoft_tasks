# Spam SMS Detection

CODSOFT Machine Learning Internship — Task 4

This project builds a model that can tell whether an SMS message is spam or a
normal (ham) message. It uses TF-IDF to turn the text into numbers, then trains
a few different classifiers on it and picks whichever one does best.

## How it works

1. Clean the text (lowercase, remove links/numbers/punctuation).
2. Convert messages to TF-IDF vectors.
3. Train 3 models and compare them:
   - Naive Bayes
   - Logistic Regression
   - SVM
4. Print out accuracy/precision/recall/F1 for each one.
5. Save whichever model got the best F1 score, along with the vectorizer.

## 📁 Project Structure

```
spam_sms_detection/
├── data/
│   └── spam.csv              # labeled dataset (label, message)
├── model/
│   ├── spam_classifier.pkl   # trained model (created after running train.py)
│   └── tfidf_vectorizer.pkl  # fitted TF-IDF vectorizer
├── src/
│   ├── train.py              # trains & evaluates all 3 models
│   └── predict.py            # classify a new message
├── requirements.txt
└── README.md
```

## ⚙️ Setup

```bash
pip install -r requirements.txt
```

## 🚀 Usage

**1. Train the models:**
```bash
python src/train.py
```
This prints accuracy/precision/recall/F1 for all 3 models and saves the best one.

**2. Classify a new message:**
```bash
python src/predict.py "Congratulations! You've won a free prize, click here now!"
python src/predict.py "Hey, are we still on for lunch tomorrow?"
```

## 📊 About the Dataset

This project uses the **SMS Spam Collection Dataset** (5,572 real SMS messages,
4,825 ham / 747 spam), the standard dataset referenced by the CodSoft ML internship.
`data/spam.csv` has two columns: `label` (`ham`/`spam`) and `message`.

## 📈 Results (on the full dataset, 80/20 train-test split)

| Model                  | Accuracy | Precision (spam) | Recall (spam) | F1 (spam) |
|-------------------------|----------|-------------------|-----------------|------------|
| Naive Bayes             | 97.4%    | 0.99              | 0.80            | 0.886      |
| Logistic Regression     | 95.8%    | 0.98              | 0.69            | 0.807      |
| **Support Vector Machine** | **98.0%**  | **0.97**              | **0.87**            | **0.916**      |

**SVM was auto-selected as the best model** (highest F1-score) and saved to
`model/spam_classifier.pkl`. Naive Bayes has near-perfect precision but misses more
spam (lower recall); SVM gives the best overall balance.

## ✍️ Notes for Submission

- Push this whole folder to your `CODSOFT` GitHub repository.
- Record a short demo video running `train.py` and `predict.py`, and post it on
  LinkedIn tagging `@CODSOFT` with `#codsoft`.
