# IMDB Movie Review Sentiment Analysis

Binary sentiment classification (positive/negative) of the 50,000 IMDB movie reviews. The project compares classical machine learning models with simple neural networks on the same TF-IDF features, using 5-fold stratified cross-validation. Built for an NLP course (MSc, 2024–2025).

**Stack:** Python, scikit-learn, PyTorch, NLTK, imbalanced-learn, pandas, matplotlib, seaborn

## Pipeline

1. **Preprocessing:** lower-casing, removal of `<br>` tags, punctuation and digits, stop-word removal and lemmatisation (NLTK)
2. **Features:** TF-IDF with unigrams and bigrams, capped at 5,000 features
3. **Evaluation:** stratified 5-fold cross-validation, with SMOTE applied to the training folds only
4. **Models**
   - Logistic Regression
   - Random Forest
   - 1D CNN (PyTorch): 128 filters, kernel size 5, max-pooling, fully connected output
   - MLP (PyTorch): 128 → 64 → output, ReLU
5. **Metrics:** accuracy, precision, recall, F1 and ROC-AUC per fold and averaged, plus ROC curves and bar charts comparing the models

## Running it

```bash
pip install -r requirements.txt
python nlpProject.py
```

The script downloads the NLTK stop-word and WordNet data on first run and expects `IMDB-Dataset.csv` in the same folder.

## Files

- `nlpProject.py`: the full pipeline
- `IMDB-Dataset.csv`: the 50,000-review dataset
- `Documentation.pdf`: documentation of the models and evaluation
- `MSc-AIVC NLP εργασία 2024-2025.pdf`: the assignment brief (Greek)
