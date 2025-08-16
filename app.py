import streamlit as st
import PyPDF2, pickle, re

def clean_text(t: str) -> str:
    t = t.lower()
    t = re.sub(r"[^a-z0-9\s]", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t

@st.cache_resource
def load_artifacts():
    with open("model.pkl", "rb") as f:
        model = pickle.load(f)
    with open("vectorizer.pkl", "rb") as f:
        vectorizer = pickle.load(f)
    return model, vectorizer

def extract_text_from_pdf(file) -> str:
    try:
        reader = PyPDF2.PdfReader(file)
        text = ""
        for page in reader.pages:
            t = page.extract_text() or ""
            text += t + "\n"
        return text
    except Exception:
        return ""

st.set_page_config(page_title="Resume Analyzer", page_icon="🧠")
st.title("Resume Analyzer (ML/NLP)")
st.write("Upload a resume PDF or paste text. The app predicts the closest job category.")

uploaded_file = st.file_uploader("Upload Resume (PDF)", type=["pdf"])
raw_text = st.text_area("...or paste resume text here")

model, vectorizer = load_artifacts()

text = ""
if uploaded_file is not None:
    text = extract_text_from_pdf(uploaded_file)
if raw_text.strip():
    text = raw_text.strip()

col1, col2 = st.columns(2)
with col1:
    run = st.button("Analyze")
with col2:
    st.download_button("Download Sample Text", data="Python, Pandas, React, HR analytics ...", file_name="sample.txt")

if run:
    if not text.strip():
        st.warning("Please upload a PDF or paste some resume text.")
    else:
        cleaned = clean_text(text)
        X = vectorizer.transform([cleaned])
        pred = model.predict(X)[0]
        st.success(f"Predicted Job Category: **{pred}**")
