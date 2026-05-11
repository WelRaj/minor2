from flask import Flask, render_template, request, jsonify
import pickle
import re
import json

from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

# -----------------------
# Initialize App
# -----------------------
app = Flask(__name__)

# -----------------------
# Load Models
# -----------------------
nb_model = pickle.load(open('nb_model.pkl', 'rb'))
lr_model = pickle.load(open('lr_model.pkl', 'rb'))
svm_model = pickle.load(open('svm_model.pkl', 'rb'))
lgb_model = pickle.load(open('lgb_model.pkl', 'rb'))
cv = pickle.load(open('vectorizer.pkl', 'rb'))

# -----------------------
# Load BEST model (based on F1)
# -----------------------
with open("best_model.json", "r") as f:
    best_model_name = json.load(f)["model"]

if best_model_name == "nb":
    model = nb_model
elif best_model_name == "lr":
    model = lr_model
elif best_model_name == "lgb":
    model = lgb_model
else:
    model = svm_model

print("🔥 Using Best Model:", best_model_name.upper())

# -----------------------
# Preprocessing
# -----------------------
ps = PorterStemmer()
stop_words = set(stopwords.words('english'))

def preprocess(text):
    review = re.sub('[^a-zA-Z]', ' ', text)
    review = review.lower().split()
    review = [ps.stem(word) for word in review if word not in stop_words]
    return ' '.join(review)

# -----------------------
# Routes
# -----------------------
@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json['message']

    processed = preprocess(data)
    vector = cv.transform([processed])

    # Prediction using BEST model
    prediction = model.predict(vector)[0]

    # Confidence (if available)
    if hasattr(model, "predict_proba"):
        prob = model.predict_proba(vector)[0][1]
    else:
        prob = 0.5  # fallback

    # -----------------------
    # Spam Type Classification
    # -----------------------
    if prediction == 1:
        msg = data.lower()

        if any(word in msg for word in ["win", "prize", "lottery", "cash"]):
            spam_type = "🎁 Lottery / Prize Scam"
            desc = "This message tries to lure you with fake rewards."

        elif any(word in msg for word in ["bank", "account", "otp", "verify", "password"]):
            spam_type = "🏦 Phishing Scam"
            desc = "This message tries to steal sensitive information."

        elif any(word in msg for word in ["offer", "discount", "sale", "deal"]):
            spam_type = "🛒 Promotional Spam"
            desc = "Marketing or advertising message."

        elif any(word in msg for word in ["urgent", "immediately", "act now"]):
            spam_type = "⚠️ Urgency Scam"
            desc = "Creates panic to force quick action."

        elif any(word in msg for word in ["sim", "deactivate", "blocked"]):
            spam_type = "📱 SIM Deactivation Scam"
            desc = "Fake telecom warning to scare users."

        else:
            spam_type = "🚫 General Spam"
            desc = "Suspicious message."

        result = "🚨 Spam Message"

    else:
        spam_type = "✅ Safe Message"
        desc = "This message looks normal."
        result = "✅ Not Spam"

    return jsonify(
        result=result,
        type=spam_type,
        description=desc,
        model_used=best_model_name.upper(),
        confidence=round(prob * 100, 2)
    )

# -----------------------
# Run App
# -----------------------
if __name__ == "__main__":
    app.run(debug=True)