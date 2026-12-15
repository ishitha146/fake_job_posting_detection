# 🔎 Fake Job Posting Detection

**Machine learning model that flags fraudulent job postings using TF-IDF text features and company credibility features, with a Streamlit app for live checks**


## 📘 Overview

**Fake Job Posting Detection** is a classification project that predicts whether a job posting is real or fake.

The model reads the text of a posting (title, company profile, description, requirements and benefits) and a set of company credibility signals (company logo, screening questions, salary range and others). A Random Forest classifier combines both and returns a fraud score. A small Streamlit app lets anyone paste a posting and get back "Fake" or "Real".


## 🎯 Problem Statement

Fake job postings are used to collect personal data, charge "registration fees" or pull job seekers into scams. Platforms receive thousands of postings a day, too many to review by hand, and fake ones make up only a small share, so they are easy to miss.

This project addresses the problem by:

* Learning the language patterns of fake postings from labelled data.
* Adding company credibility features that fake postings often lack.
* Tuning the model for the rare fake class, where plain accuracy is misleading.
* Giving a simple interface that returns a verdict and a fraud score.


## 💡 Objective

The goal is to catch as many fake postings as possible while keeping false alarms low, measured by precision, recall and F1 on the fake class.


## ⚙️ Technology Stack

| Category | Tool / Platform |
| --- | --- |
| Language | **Python** |
| Data processing | **pandas, NumPy** |
| Text features | **scikit-learn TF-IDF (NLP)** |
| Model | **scikit-learn Random Forest** |
| Visualisation | **Matplotlib, Seaborn** |
| App | **Streamlit** |
| Dataset | **Kaggle: Real / Fake Job Posting Prediction** |


## 🏗️ Architecture

```mermaid
flowchart TB
    subgraph TRAIN["Training: train.py (offline, run once)"]
        D[(data/fake_job_postings.zip<br/>Kaggle EMSCAD)]
        EDA["EDA plots<br/>reports/figures"]
        CLEAN["Cleaning<br/>drop duplicates"]
        FEAT["src/features.py<br/>clean text + credibility flags"]
        subgraph PIPE["scikit-learn Pipeline"]
            TFIDF["TfidfVectorizer<br/>5,000 terms, 1-2 grams"]
            SCALE["MinMaxScaler<br/>9 credibility features"]
            RF["RandomForestClassifier<br/>400 trees, balanced"]
            TFIDF --> RF
            SCALE --> RF
        end
        CV["5-fold CV<br/>threshold tuning"]
        M[(models/model.joblib<br/>pipeline + threshold 0.28)]
        D --> EDA
        D --> CLEAN --> FEAT --> PIPE --> CV --> M
    end

    subgraph SERVE["Prediction: app.py (Streamlit)"]
        FORM["Form input<br/>title, description, flags"]
        FEAT2["src/features.py<br/>same feature code"]
        PRED["pipeline.predict_proba"]
        OUT["FAKE / REAL<br/>+ fraud score"]
        FORM --> FEAT2 --> PRED --> OUT
    end

    M --> PRED
```

Training and prediction share one feature module (`src/features.py`), so the app builds features exactly the way the model saw them during training. The whole pipeline (TF-IDF, scaler and Random Forest) is saved as one object, which is why the app needs no separate backend.


## 📂 Dataset

[Real / Fake Job Posting Prediction](https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction) on Kaggle, the EMSCAD dataset from the University of the Aegean. It has 17,880 postings, of which 866 (4.8%) are fake. A zipped copy is in `data/`, and `train.py` unzips it on first run.


## 🔁 Workflow Explanation


### **1️ exploratory data analysis**

`train.py` checks class balance, missing values per column and the fraud rate for each credibility feature. Plots are saved to `reports/figures/`.


### **2️ data cleaning**

281 exact duplicate postings are dropped so the same ad cannot appear in both training and test data. Text is lowercased, HTML is removed, and URLs, emails and phone numbers are replaced with placeholder tokens.


### **3️ feature engineering**

`src/features.py` builds two kinds of features:

* **Text:** TF-IDF on single words and word pairs, 5,000 terms, English stop words removed.
* **Credibility:** telecommuting, has company logo, has screening questions, has company profile, has requirements, has benefits, has salary range, has department, and the log of the description length.


### **4️ model comparison**

Four models are trained on a stratified 80/20 split: Logistic Regression, Linear SVM, Complement Naive Bayes and Random Forest.


### **5️ threshold tuning**

At the default 0.5 cutoff the Random Forest caught only 57% of fake postings. The cutoff is tuned for F1 using 5-fold cross validation on the training set only, which gave 0.28. The test set is not used until the final evaluation.


### **6️ evaluation**

The final model is scored on the held out test set with precision, recall, F1, accuracy and ROC-AUC. The trained pipeline and threshold are saved to `models/model.joblib`.


### **7️ streamlit app**

`app.py` loads the saved model, takes a posting from a form and shows FAKE or REAL with the fraud score. It includes a suspicious and a legitimate example to try.


## 🔁 Flow Diagram

```mermaid
flowchart LR
    A[Kaggle EMSCAD<br/>17,880 postings] --> B[EDA]
    B --> C[Cleaning<br/>drop duplicates]
    C --> D[TF-IDF text features]
    C --> E[Credibility features]
    D --> F[Random Forest]
    E --> F
    F --> G[Threshold tuning<br/>5-fold CV]
    G --> H[Test set evaluation]
    H --> I[Streamlit app]
```


## 🧠 How the Model Makes Decisions

The Random Forest is a set of 400 decision trees. Each tree looks at a random part of the data and features, and the fraud score is the share of trees that vote "fake". If the score is at least 0.28, the posting is labelled fake.

The signals that matter most, from the model's feature importances and the data:

* **No company profile:** 17.7% of these postings are fake, against 1.9% of postings with a profile. This is the most important feature.
* **No company logo:** 15.9% fake against 2.0%. The second most important feature.
* **Scam wording:** phrases such as "data entry", "earn" and "work home" are among the top text features.
* **No screening questions:** 6.8% fake against 2.8%.
* **A stated salary range:** 7.8% fake against 4.3% without one, probably because scams advertise pay to attract applicants.

![Fraud rate by feature](reports/figures/fraud_rate_by_feature.png)


## 📊 Results

Scores on the held out test set (3,520 postings, 171 fake). Precision, recall and F1 are for the fake class.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
| --- | --- | --- | --- | --- | --- |
| Logistic Regression | 0.973 | 0.668 | 0.883 | 0.761 | 0.992 |
| Linear SVM | 0.984 | 0.907 | 0.743 | 0.817 | 0.992 |
| Complement Naive Bayes | 0.875 | 0.274 | 0.953 | 0.426 | 0.973 |
| Random Forest (threshold 0.5) | 0.979 | 1.000 | 0.573 | 0.729 | 0.991 |
| **Random Forest (tuned threshold 0.28)** | **0.982** | **0.864** | **0.743** | **0.799** | **0.991** |

Accuracy alone is misleading here: a model that calls every posting real would score 95%. F1 on the fake class is the number to watch. Threshold tuning lifted the Random Forest's recall from 0.57 to 0.74 while keeping precision at 0.86.

![Confusion matrix](reports/figures/confusion_matrix.png)


## ⚙️ **Setup Steps**

1. **Install Python 3.10 or later.**

2. **Clone the repository:**

   ```bash
   git clone https://github.com/ishitha146/fake_job_posting_detection.git
   cd fake_job_posting_detection
   ```

3. **Install the libraries:**

   ```bash
   pip install -r requirements.txt
   ```

---

## 🚀 **How to Use**

1. **Retrain the model (optional):** a trained model is already in `models/`.

   ```bash
   python train.py
   ```

2. **Start the app:**

   ```bash
   streamlit run app.py
   ```

3. **Check a posting:** paste the details or load an example, then click **Check posting**.

4. **Put it online (optional):** deploy the repo on [Streamlit Community Cloud](https://share.streamlit.io) with `app.py` as the entry point. No separate backend is needed.


## 📤 Output

* A verdict, **FAKE** or **REAL**, with the fraud score and the threshold.
* A model performance table and confusion matrix inside the app.
* `reports/metrics.json` with every model's scores.
* `reports/figures/` with EDA plots, the confusion matrix, the precision-recall curve, the model comparison and the top 20 features.


## 🧩 Workflow Summary

| Step | Function |
| --- | --- |
| EDA | Class balance, missing values, fraud rate by feature |
| Cleaning | Removes duplicates, cleans text |
| Features | TF-IDF text plus credibility features |
| Model comparison | Four classifiers on the same split |
| Threshold tuning | Cutoff chosen by cross validation on training data |
| Evaluation | Precision, recall, F1 on the held out test set |
| App | Live predictions in Streamlit |


## 🔒 Error Handling & Stability

* **Class imbalance:** balanced class weights and a tuned threshold instead of the default 0.5.
* **Data leakage:** duplicates removed before splitting; the threshold is chosen without the test set.
* **Missing fields:** empty text fields become empty strings and missing flags become 0, so the app works on partial input.
* **Empty input:** the app asks for at least a title or description.
* **Reproducibility:** fixed random seeds for the split and the models.


## 📈 Future Enhancements

* **Transformer embeddings:** try a small BERT-style model for the text.
* **Explanations:** show which words pushed a posting towards fake.
* **More data:** add newer postings, since scam language changes over time.


## 🏁 Conclusion

**Fake Job Posting Detection** shows that combining text features with simple company credibility signals catches most fake postings in a heavily imbalanced dataset. Tuning the decision threshold, instead of relying on accuracy, raised the share of fake postings caught from 57% to 74% at 86% precision.
