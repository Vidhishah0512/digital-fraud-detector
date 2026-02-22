import re
import os
import math
import joblib
import tldextract
import Levenshtein

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier


MODEL_FILE = "hybrid_model.pkl"




KNOWN_BRANDS = [
    "amazon","flipkart","paypal","google","microsoft",
    "netflix","instagram","facebook","whatsapp",
    "hdfc","icici","sbi","axis","kotak","rbi"
]

OFFICIAL_DOMAINS = {
    "amazon": "amazon.com",
    "paypal": "paypal.com",
    "google": "google.com",
    "axis": "axisbank.com",
    "sbi": "sbi.co.in",
    "hdfc": "hdfcbank.com",
    "icici": "icicibank.com",
    "microsoft": "microsoft.com",
    "netflix": "netflix.com",
    "rbi": "rbi.org.in"
}

URGENCY_WORDS = {
    "urgent","immediately","now","limited","expires",
    "act","today","last","final","within"
}

FEAR_WORDS = {
    "blocked","suspend","legal","penalty",
    "risk","terminated","blacklisted","frozen"
}

AUTHORITY_WORDS = {
    "bank","government","tax","income",
    "official","support","compliance","rbi"
}

SUSPICIOUS_PATTERNS = [
    r"verify your account",
    r"click here",
    r"reset password",
    r"confirm identity",
    r"login immediately",
    r"update your kyc",
    r"you have won",
    r"claim your reward",
    r"unauthorized transaction"
]

FRAUD_KEYWORDS = {
    "otp","verify","bank","account","password",
    "click","link","prize","win","reward",
    "suspend","blocked","update","kyc",
    "offer","confirm","legal","penalty",
    "refund","alert","security","loan",
    "crypto","bitcoin","investment"
}

SUSPICIOUS_TLDS = {
    ".xyz",".top",".click",".live",".info",".tk",".ml",".cf"
}

SHORTENED_URLS = {
    "bit.ly","tinyurl","goo.gl","t.co","rb.gy","ow.ly"
}

MONEY_REQUEST_TERMS = {
    "transfer","upi","pay","send money","wire","wallet"
}

OTP_REQUEST_PATTERNS = [
    r"share.*otp",
    r"provide.*otp",
    r"tell.*otp",
    r"forward.*otp"
]



def load_or_create_model():
    if not os.path.exists(MODEL_FILE):
        raise Exception("Model not found. Run: python train_model.py first.")
    print("Loading trained hybrid model...")
    return joblib.load(MODEL_FILE)


vectorizer, lr_model, rf_model = load_or_create_model()



def calculate_entropy(text):
    if len(text) == 0:
        return 0
    prob = [float(text.count(c)) / len(text) for c in set(text)]
    return -sum([p * math.log2(p) for p in prob if p > 0])




def rule_engine(text):
    score = 0
    text_lower = text.lower()
    tokens = set(text_lower.split())

    score += len(FRAUD_KEYWORDS.intersection(tokens)) * 7

    if URGENCY_WORDS.intersection(tokens):
        score += 12

    if FEAR_WORDS.intersection(tokens):
        score += 12

    if AUTHORITY_WORDS.intersection(tokens):
        score += 8

    for pattern in SUSPICIOUS_PATTERNS:
        if re.search(pattern, text_lower):
            score += 18

    for pattern in OTP_REQUEST_PATTERNS:
        if re.search(pattern, text_lower):
            score += 25

    if MONEY_REQUEST_TERMS.intersection(tokens):
        score += 20

    if text.count("!") >= 3:
        score += 8

    return min(score, 100)




def detect_brand_impersonation(text):
    score = 0
    detected_brand = None
    text_lower = text.lower()

    for brand in KNOWN_BRANDS:
        if brand in text_lower:
            score += 15
            detected_brand = brand

    return score, detected_brand



def domain_intelligence(text, detected_brand):
    score = 0
    hard_trigger = False

    url_pattern = r"(https?://\S+|www\.\S+)"
    urls = re.findall(url_pattern, text.lower())

    for url in urls:
        extracted = tldextract.extract(url)
        domain = extracted.domain + "." + extracted.suffix


        if "." + extracted.suffix in SUSPICIOUS_TLDS:
            score += 25


        for short in SHORTENED_URLS:
            if short in url:
                score += 20

    
        entropy = calculate_entropy(extracted.domain)
        if entropy > 4:
            score += 20

     
        for brand in KNOWN_BRANDS:
            similarity = Levenshtein.ratio(extracted.domain, brand)
            if 0.65 < similarity < 0.95:
                score += 30


        if detected_brand and detected_brand in OFFICIAL_DOMAINS:
            official = OFFICIAL_DOMAINS[detected_brand]
            if official not in domain:
                score += 40
                hard_trigger = True

    return min(score, 100), hard_trigger



def ml_prediction(text):
    try:
        X = vectorizer.transform([text])
        lr_prob = lr_model.predict_proba(X)[0][1]
        rf_prob = rf_model.predict_proba(X)[0][1]
        combined = (0.5 * lr_prob + 0.5 * rf_prob) * 100
        return round(combined, 2)
    except:
        return 0



def analyze_message(text):

    rule_score = rule_engine(text)
    ml_score = ml_prediction(text)
    brand_score, detected_brand = detect_brand_impersonation(text)
    domain_score, hard_trigger = domain_intelligence(text, detected_brand)

    final_score = (
        0.55 * ml_score +
        0.20 * rule_score +
        0.10 * brand_score +
        0.15 * domain_score
    )

    if hard_trigger:
        final_score = max(final_score, 80)

    final_score = min(round(final_score, 2), 100)

    if final_score < 30:
        risk = "Low"
    elif final_score < 65:
        risk = "Medium"
    else:
        risk = "High"

    explanation = generate_advanced_explanation(
        risk, final_score,
        ml_score, rule_score,
        brand_score, domain_score
    )

    return risk, final_score, explanation


def generate_advanced_explanation(
    risk, score,
    ml, rule, brand, domain
):

    breakdown = (
        f"Risk Level: {risk} ({score}%)\n\n"
        f"Detection Breakdown:\n"
        f"- ML Model Score: {ml}%\n"
        f"- Rule Engine Score: {rule}%\n"
        f"- Brand Detection Score: {brand}%\n"
        f"- Domain Intelligence Score: {domain}%\n\n"
    )

    if risk == "High":
        summary = (
            "This message contains strong phishing indicators such as "
            "impersonation patterns, urgency tactics, suspicious domains, "
            "or deceptive link structures."
        )

    elif risk == "Medium":
        summary = (
            "This message shows moderate behavioral markers aligned with "
            "common scam strategies and requires caution."
        )

    else:
        summary = (
            "This communication appears consistent with legitimate patterns "
            "and does not contain strong fraud indicators."
        )

    return breakdown + summary