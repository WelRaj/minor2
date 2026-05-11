print("STARTED MODEL")

import pandas as pd
import re
import pickle
import nltk
import json
import matplotlib.pyplot as plt

from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, f1_score

from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from lightgbm import LGBMClassifier

# -----------------------
# Download stopwords
# -----------------------
nltk.download('stopwords')

# -----------------------
# Preprocessing
# -----------------------
ps = PorterStemmer()
stop_words = set(stopwords.words('english'))

# -----------------------
# Load dataset
# -----------------------
messages = pd.read_csv(
    'SMSSpamCollection.txt',
    sep='\t',
    names=["label", "message"]
)

# -----------------------
# Text preprocessing
# -----------------------
corpus = []
for i in range(len(messages)):
    review = re.sub('[^a-zA-Z]', ' ', messages['message'][i])
    review = review.lower().split()
    review = [ps.stem(word) for word in review if word not in stop_words]
    corpus.append(' '.join(review))

# -----------------------
# Feature extraction
# -----------------------
cv = TfidfVectorizer(max_features=3000, ngram_range=(1,2))
X = cv.fit_transform(corpus)

# -----------------------
# Label encoding
# -----------------------
y = messages['label'].map({'ham':0,'spam':1}).values

# -----------------------
# Train-test split
# -----------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -----------------------
# Store metrics
# -----------------------
metrics = {}

# -----------------------
# Evaluation function
# -----------------------
def evaluate_model(name, model):
    pred = model.predict(X_test)

    acc = accuracy_score(y_test, pred)
    f1 = f1_score(y_test, pred)

    print("\n" + "="*50)
    print(f"{name} Results:")
    print("="*50)

    print("Accuracy:", acc)
    print("F1 Score:", f1)

    # Confusion Matrix
    cm = confusion_matrix(y_test, pred)
    print("Confusion Matrix:\n", cm)

    # Full Classification Report
    report_text = classification_report(y_test, pred)
    print("Classification Report:\n", report_text)

    # Save report (optional but useful)
    with open(f"{name}_report.txt", "w") as f:
        f.write(report_text)

    # Extract values for graphs
    report_dict = classification_report(y_test, pred, output_dict=True)

    precision = report_dict['1']['precision']
    recall = report_dict['1']['recall']

    # Store metrics
    metrics[name] = {
        "accuracy": acc,
        "precision": precision,
        "recall": recall,
        "f1": f1
    }

    return f1

# -----------------------
# Train Models
# -----------------------

print("\nTraining Naive Bayes...")
nb_model = MultinomialNB()
nb_model.fit(X_train, y_train)
nb_f1 = evaluate_model("Naive Bayes", nb_model)

print("\nTraining Logistic Regression...")
lr_model = LogisticRegression(max_iter=1000)
lr_model.fit(X_train, y_train)
lr_f1 = evaluate_model("Logistic Regression", lr_model)

print("\nTraining SVM...")
svm_model = SVC(kernel='linear', probability=True, random_state=42)
svm_model.fit(X_train, y_train)
svm_f1 = evaluate_model("SVM", svm_model)

print("\nTraining LightGBM...")
lgb_model = LGBMClassifier(
    n_estimators=200,
    learning_rate=0.1,
    num_leaves=31,
    class_weight='balanced',
    random_state=42
)
lgb_model.fit(X_train, y_train)
lgb_f1 = evaluate_model("LightGBM", lgb_model)

# -----------------------
# Select BEST model (F1)
# -----------------------
f1_scores = {
    "nb": nb_f1,
    "lr": lr_f1,
    "svm": svm_f1,
    "lgb": lgb_f1
}

best_model_name = max(f1_scores, key=f1_scores.get)

print("\n🔥 BEST MODEL:", best_model_name.upper())

# Save best model name
with open("best_model.json", "w") as f:
    json.dump({"model": best_model_name}, f)

# -----------------------
# Save models
# -----------------------
pickle.dump(nb_model, open('nb_model.pkl','wb'))
pickle.dump(lr_model, open('lr_model.pkl','wb'))
pickle.dump(svm_model, open('svm_model.pkl','wb'))
pickle.dump(lgb_model, open('lgb_model.pkl','wb'))
pickle.dump(cv, open('vectorizer.pkl','wb'))

print("\nAll models saved successfully!")

# -----------------------
# Plot function (with values)
# -----------------------
def plot_graph(values, title, filename):
    plt.figure()
    bars = plt.bar(models, values)

    plt.title(title)
    plt.xlabel("Models")
    plt.ylabel("Score")
    plt.xticks(rotation=30)

    # Add values on top
    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2,
                 yval,
                 round(yval, 4),
                 ha='center',
                 va='bottom')

    plt.savefig(filename)
    plt.show()

# -----------------------
# Prepare graph data
# -----------------------
models = list(metrics.keys())

accuracy = [metrics[m]["accuracy"] for m in models]
precision = [metrics[m]["precision"] for m in models]
recall = [metrics[m]["recall"] for m in models]
f1 = [metrics[m]["f1"] for m in models]

# -----------------------
# Generate graphs
# -----------------------
plot_graph(accuracy, "Accuracy", "accuracy.png")
plot_graph(precision, "Precision", "precision.png")
plot_graph(recall, "Recall", "recall.png")
plot_graph(f1, "F1 Score", "f1_score.png")