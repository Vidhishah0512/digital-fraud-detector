import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score

MODEL_FILE = "hybrid_model.pkl"
DATASET_FILE = "Phishing_Email.csv"

print("Loading dataset...")
df = pd.read_csv(DATASET_FILE)

print("Original Columns:", df.columns)

df.columns = df.columns.str.strip().str.lower()

df = df.rename(columns={
    "email text": "text",
    "email type": "label"
})

df = df[["text", "label"]].dropna()

df["label"] = df["label"].str.strip().str.lower()

df["label"] = df["label"].apply(
    lambda x: 1 if "phish" in x else 0
)

print("Total samples:", len(df))
print("Scam samples:", df['label'].sum())
print("Legit samples:", len(df) - df['label'].sum())


X_train, X_test, y_train, y_test = train_test_split(
    df['text'],
    df['label'],
    test_size=0.2,
    random_state=42,
    stratify=df['label']
)


vectorizer = TfidfVectorizer(
    ngram_range=(1,2),
    stop_words='english',
    max_features=10000
)

X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

print("Training Logistic Regression...")

lr_model = LogisticRegression(
    max_iter=2000,
    class_weight='balanced'
)

lr_model.fit(X_train_vec, y_train)


print("Training Random Forest...")

rf_model = RandomForestClassifier(
    n_estimators=200,
    class_weight='balanced',
    n_jobs=-1
)

rf_model.fit(X_train_vec, y_train)


print("\nEvaluating...")

lr_pred = lr_model.predict(X_test_vec)
rf_pred = rf_model.predict(X_test_vec)

print("\nLogistic Regression Accuracy:",
      accuracy_score(y_test, lr_pred))

print("\nRandom Forest Accuracy:",
      accuracy_score(y_test, rf_pred))

print("\nClassification Report (LR):")
print(classification_report(y_test, lr_pred))


joblib.dump((vectorizer, lr_model, rf_model), MODEL_FILE)
import json
import datetime

metadata = {
    "version": datetime.datetime.now().strftime("%Y%m%d%H%M%S"),
    "last_trained": str(datetime.datetime.now())
}

with open("model_metadata.json", "w") as f:
    json.dump(metadata, f, indent=4)

print("Model metadata saved.")

print("\nModel saved successfully as", MODEL_FILE)