# Fake job posting detection

A Random Forest classifier that flags fraudulent job postings, with a small Streamlit app where you paste a posting and get back "Fake" or "Real" plus a fraud score.

The model uses two kinds of input. TF-IDF features come from the posting text (title, company profile, description, requirements, benefits). Company credibility features come from the structured fields: whether the posting has a company logo, screening questions, a company profile, a salary range, a department, and how long the description is.

## Dataset

[Real / Fake Job Posting Prediction](https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction) on Kaggle (the EMSCAD dataset from the University of the Aegean). It has 17,880 postings, of which 866 (4.8%) are fake. A zipped copy is in `data/`, and `train.py` unzips it on first run.

## What the pipeline does

1. EDA: class balance, missing values per column, fraud rate by each credibility feature. Plots go to `reports/figures/`.
2. Cleaning: drops 281 exact duplicate postings so the same ad can't appear in both train and test, lowercases text, and replaces URLs, emails and phone numbers with placeholder tokens.
3. Features: TF-IDF on unigrams and bigrams (5,000 terms, English stop words removed) plus 9 credibility features.
4. Model comparison on a stratified 80/20 split: Logistic Regression, Linear SVM, Complement Naive Bayes and Random Forest.
5. Final model: Random Forest (400 trees, balanced class weights). At the default 0.5 cutoff it caught only 57% of fake postings, so the decision threshold is tuned for F1 using 5-fold cross validation on the training set. The test set is not touched until the final evaluation.

## Results

Scores on the held out test set (3,520 postings, 171 fake). Precision, recall and F1 are for the fake class.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.973 | 0.668 | 0.883 | 0.761 | 0.992 |
| Linear SVM | 0.984 | 0.907 | 0.743 | 0.817 | 0.992 |
| Complement Naive Bayes | 0.875 | 0.274 | 0.953 | 0.426 | 0.973 |
| Random Forest (threshold 0.5) | 0.979 | 1.000 | 0.573 | 0.729 | 0.991 |
| Random Forest (tuned threshold 0.28) | 0.982 | 0.864 | 0.743 | 0.799 | 0.991 |

Accuracy alone is misleading here: a model that calls every posting real would score 95%. F1 on the fake class is the number to watch. Threshold tuning lifted the Random Forest's recall from 0.57 to 0.74 while keeping precision at 0.86.

![Confusion matrix](reports/figures/confusion_matrix.png)
![Fraud rate by feature](reports/figures/fraud_rate_by_feature.png)

Postings without a company logo or company profile are fake far more often than those with one, which is why the credibility features help the text model.

## Run it

```bash
pip install -r requirements.txt
python train.py          # optional, a trained model is already in models/
streamlit run app.py
```

The app loads `models/model.joblib` directly, so there is no separate backend. To put it online, deploy the repo on [Streamlit Community Cloud](https://share.streamlit.io) with `app.py` as the entry point.

## Project layout

```
app.py              Streamlit front end
train.py            EDA, training, evaluation, saves the model
src/features.py     text cleaning and credibility features (used by both)
models/model.joblib trained pipeline and tuned threshold
reports/            metrics.json and figures
data/               zipped Kaggle dataset
```
