import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

messages = [
    "Your bank account is blocked verify OTP immediately",
    "Click this link to win prize now",
    "Urgent update your KYC or account will suspend",
    "You won lottery reward claim now",
    "Verify your password immediately",
    "Limited offer click here to claim reward",
    "Government tax refund click link now",
    "Income tax penalty legal action",
    "Your ATM card blocked call now",
    "Confirm account or it will suspend",
    "Claim your free reward today",
    "Update banking details immediately",

    # SAFE
    "Meeting scheduled tomorrow at 10am",
    "Happy birthday have a great day",
    "Please send the project report",
    "Let us catch up this weekend",
    "Your Amazon order has been delivered",
    "Class starts at 9am tomorrow",
    "Dinner tonight at 8?",
    "Your package has arrived safely",
    "Reminder for dentist appointment",
    "Team meeting link for tomorrow",
    "Project submission deadline extended",
    "Your electricity bill is generated"
]

labels = [1]*12 + [0]*12

vectorizer = TfidfVectorizer(
    ngram_range=(1,2),
    stop_words='english',
    max_features=500
)

X = vectorizer.fit_transform(messages)

model = LogisticRegression(
    class_weight='balanced',
    max_iter=1000
)

model.fit(X, labels)

joblib.dump((model, vectorizer), "fraud_model.pkl")

print("Improved model trained and saved.")