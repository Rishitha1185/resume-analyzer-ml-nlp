# Resume Analyzer (ML/NLP)

A beginner-friendly Streamlit app that predicts a resume's job category using TF-IDF + KNN.

## Quick Start
```bash
pip install -r requirements.txt
streamlit run app.py
```
(Optional) If you add more training samples in `dataset/*`, re-train:
```bash
python train_model.py
```

## Project Structure
- app.py — Streamlit UI to upload PDFs or paste text
- train_model.py — script to train TF-IDF + KNN on dataset
- dataset/* — add .txt samples for each category
- model.pkl / vectorizer.pkl — trained artifacts (already included)
- requirements.txt — libraries to install

## Notes
- The included model is trained on minimal samples for demo.
- Add more .txt examples per category and run `python train_model.py` to improve accuracy.
