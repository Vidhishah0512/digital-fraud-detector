from flask import Flask, render_template, request, jsonify, redirect
import datetime
import csv
import os
import json
import matplotlib
import hybrid_engine
from flask import flash
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from hybrid_engine import analyze_message

app = Flask(__name__)

HISTORY_FILE = "history.csv"
CHAT_FILE = "chat_history.json"
LOCK_FILE = "training.lock"

app.secret_key = "fraudshield_super_secret_key_2026"


def load_chat():
    if os.path.exists(CHAT_FILE):
        with open(CHAT_FILE, "r") as f:
            return json.load(f)
    return []

def save_chat(chat_data):
    with open(CHAT_FILE, "w") as f:
        json.dump(chat_data, f, indent=4)


def get_model_metadata():
    if os.path.exists("model_metadata.json"):
        with open("model_metadata.json", "r") as f:
            return json.load(f)
    return {"version": "N/A", "last_trained": "Never"}



def get_dashboard_stats():
    high = medium = low = total = 0

    if os.path.exists(HISTORY_FILE):
        with open(HISTORY_FILE, "r") as file:
            reader = csv.reader(file)
            for row in reader:
                if len(row) >= 3:
                    total += 1
                    if row[2] == "High":
                        high += 1
                    elif row[2] == "Medium":
                        medium += 1
                    elif row[2] == "Low":
                        low += 1

    return {
        "high": high,
        "medium": medium,
        "low": low,
        "total": total
    }



def generate_dashboard_chart():

    if not os.path.exists(HISTORY_FILE):
        return None

    high = medium = low = 0

    with open(HISTORY_FILE, "r") as file:
        reader = csv.reader(file)
        for row in reader:
            if len(row) >= 3:
                if row[2] == "High":
                    high += 1
                elif row[2] == "Medium":
                    medium += 1
                elif row[2] == "Low":
                    low += 1

    labels = ["High", "Medium", "Low"]
    values = [high, medium, low]

    plt.figure()
    plt.pie(values, labels=labels, autopct='%1.1f%%')
    plt.title("Fraud Risk Distribution")

    if not os.path.exists("static"):
        os.makedirs("static")

    chart_path = "static/dashboard.png"
    plt.savefig(chart_path)
    plt.close()

    return chart_path


@app.route("/", methods=["GET", "POST"])
def index():

    chat_history = load_chat()
    metadata = get_model_metadata()

    risk = probability = explanation = None

    if request.method == "POST":
        message = request.form["message"]

        risk, probability, explanation = analyze_message(message)

 
        with open(HISTORY_FILE, "a", newline="") as file:
            writer = csv.writer(file)
            writer.writerow([datetime.datetime.now(), message, risk, probability])


        chat_history.append({
            "time": str(datetime.datetime.now()),
            "message": message,
            "risk": risk,
            "probability": probability
        })
        save_chat(chat_history)

    return render_template(
        "index.html",
        risk=risk,
        probability=probability,
        explanation=explanation,
        chat_history=chat_history,
        model_version=metadata["version"],
        last_trained=metadata["last_trained"]
    )


@app.route("/new_chat")
def new_chat():
    return redirect("/")


@app.route("/clear_chat")
def clear_chat():
    save_chat([])
    flash("Chat history cleared successfully.")
    return redirect("/")


@app.route("/dashboard")
def dashboard():
    stats = get_dashboard_stats()
    generate_dashboard_chart()
    return render_template("dashboard.html", stats=stats)


@app.route("/api/analyze", methods=["POST"])
def api_analyze():
    data = request.json
    message = data.get("message", "")

    risk, probability, explanation = analyze_message(message)

    return jsonify({
        "risk": risk,
        "probability": probability,
        "explanation": explanation
    })




@app.route("/retrain", methods=["POST"])
def retrain():


    if os.path.exists(LOCK_FILE):
        flash("⚠ Training already in progress. Please wait.")
        return redirect(request.referrer or "/")

    try:
        open(LOCK_FILE, "w").close()

        print("Retraining model...")


        os.system("python train_model.py")

        hybrid_engine.vectorizer, hybrid_engine.lr_model, hybrid_engine.rf_model = hybrid_engine.load_or_create_model()

        print("Model retrained & reloaded successfully.")

        flash("Model retrained successfully!")

    except Exception as e:
        print("Retrain error:", e)
        flash("Error occurred during retraining.")

    finally:

        if os.path.exists(LOCK_FILE):
            os.remove(LOCK_FILE)

    return redirect(request.referrer or "/")


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)