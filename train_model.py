# Re-train after adding more .txt samples into dataset/*
import os, pickle, re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import KNeighborsClassifier

BASE = os.path.dirname(__file__)

def clean_text(t: str) -> str:
    t = t.lower()
    t = re.sub(r"[^a-z0-9\s]", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t

label_map = [("data_science", "Data Science"),
             ("web_development", "Web Development"),
             ("ai_engineer", "AI Engineer"),
             ("hr", "HR")]

texts, labels = [], []
for sub, label in label_map:
    folder = os.path.join(BASE, "dataset", sub)
    for fname in os.listdir(folder):
        if fname.endswith(".txt"):
            with open(os.path.join(folder, fname), "r", encoding="utf-8", errors="ignore") as f:
                raw = f.read()
            texts.append(clean_text(raw))
            labels.append(label)

vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(texts)

model = KNeighborsClassifier(n_neighbors=1)
model.fit(X, labels)

with open(os.path.join(BASE, "model.pkl"), "wb") as f:
    pickle.dump(model, f)
with open(os.path.join(BASE, "vectorizer.pkl"), "wb") as f:
    pickle.dump(vectorizer, f)

print("Saved model.pkl and vectorizer.pkl")
