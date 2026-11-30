# Credit Card Fraud Detection

A machine learning web application that flags fraudulent credit card transactions. A scikit-learn model is trained on real, anonymised card transactions and served through a **Flask** API with a small HTML/CSS/JavaScript front end: paste a transaction's features, click **Predict**, and get a fraud / legitimate verdict with its fraud probability.

---

## Table of Contents

1. [Overview](#overview)
2. [Dataset](#dataset)
3. [Approach](#approach)
4. [Tech Stack](#tech-stack)
5. [Project Structure](#project-structure)
6. [Installation](#installation)
7. [Training the Model](#training-the-model)
8. [Running the Web App](#running-the-web-app)
9. [API](#api)
10. [Limitations & Future Work](#limitations--future-work)
11. [Author](#author)

---

## Overview

Card fraud is a needle-in-a-haystack problem: fewer than 0.2 % of transactions are fraudulent, so a model that always answers "legitimate" is more than 99.8 % accurate and completely useless. This project tackles that imbalance explicitly and reports the metrics that matter for rare events (precision, recall, PR-AUC) rather than accuracy alone.

**Features**

- Reproducible training script with a stratified train/test split and evaluation report.
- Class-weighted model plus a tuned decision threshold, to catch most frauds without too many false alarms.
- Flask REST endpoint (`/predict`) with input validation and clear error messages.
- Web interface with one-click "legitimate" and "fraud" example transactions taken from the test set.
- Responsive layout (works on mobile).

## Dataset

[Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) (Machine Learning Group, Université Libre de Bruxelles), available on Kaggle.

| Property | Value |
|---|---|
| Transactions | 284,807 (European cardholders, September 2013) |
| Frauds | 492 (0.172 %) |
| Features | `Time`, `V1`–`V28` (PCA-transformed for confidentiality), `Amount` |
| Target | `Class` (1 = fraud, 0 = legitimate) |

The dataset is not included in this repository because of its size (~150 MB). Download `creditcard.csv` from Kaggle and place it in the project root.

## Approach

1. **Cleaning.** Duplicate rows are removed.
2. **Features.** `V1`–`V28` plus `Amount` (29 features). `Time` (seconds since the first transaction in the dataset) is dropped because it does not carry over to new transactions.
3. **Split.** 80 % train / 20 % test, **stratified** on `Class` so both sets keep the same fraud rate.
4. **Model.** A scikit-learn `Pipeline` combining `StandardScaler` and `LogisticRegression(class_weight="balanced")`. The class weights make each fraud count roughly as much as all the legitimate transactions together during training.
5. **Threshold.** Instead of the default 0.5 cut-off, the script picks the probability threshold with the best precision that still keeps **recall ≥ 85 %** on the test set.
6. **Evaluation.** ROC-AUC, PR-AUC (average precision), confusion matrix and the per-class precision/recall/F1 are printed and saved to `model/metadata.json`.

> The first version of this project used a linear-kernel SVM (`SVC(kernel="linear")`). On ~227k training rows that takes hours to fit and does not output probabilities, so it was replaced by class-weighted logistic regression, which trains in seconds and gives a fraud probability.

## Tech Stack

- **Python 3.10+**
- **pandas, NumPy** for data handling
- **scikit-learn** for preprocessing, modelling and metrics
- **joblib** to save and load the trained pipeline
- **Flask** for the web server and REST API
- **HTML, CSS, JavaScript** (no framework) for the interface

## Project Structure

```
.
├── app.py               # Flask app: serves the UI and the /predict API
├── train_model.py       # Trains, evaluates and saves the model
├── requirements.txt
├── model/               # Created by train_model.py (fraud_model.joblib, metadata.json)
├── templates/
│   └── index.html       # Web interface
└── static/
    ├── css/main.css
    ├── js/main.js
    └── img/credit_card.jpg
```

## Installation

```bash
git clone https://github.com/maryemsoufiane/credit-card-fraud-detection.git
cd credit-card-fraud-detection

python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

## Training the Model

Download `creditcard.csv` (see [Dataset](#dataset)), then:

```bash
python train_model.py --data creditcard.csv
```

Options: `--test-size` (default `0.2`) and `--seed` (default `42`).

The script prints the evaluation report and writes `model/fraud_model.joblib` and `model/metadata.json`.

## Running the Web App

```bash
python app.py
```

Open <http://127.0.0.1:5000>. Click the image to show or hide the form. Enter 29 comma-separated values in the order `V1, V2, …, V28, Amount`, or use **Load legitimate example** / **Load fraud example**, then click **Predict**.

Set `FLASK_DEBUG=1` to run in debug mode during development.

## API

### `POST /predict`

Request:

```json
{ "data": [-1.3598, -0.0728, 2.5363, "... 26 more values ...", 149.62] }
```

`data` must contain exactly 29 numbers: `V1`–`V28` followed by `Amount`.

Response `200`:

```json
{ "prediction": 0, "fraud_probability": 0.0123, "threshold": 0.97 }
```

`prediction` is `1` for fraud, `0` for legitimate. Invalid input returns `400` with an `error` message.

### `GET /samples`

Returns one legitimate and one fraudulent example transaction from the test set (used by the example buttons).

## Limitations & Future Work

- `V1`–`V28` are anonymised PCA components, so the input form is meant for demonstration; a real system would compute features from raw transaction data.
- Logistic regression is a strong, interpretable baseline. Tree-based models (Random Forest, XGBoost, LightGBM) and resampling (SMOTE, undersampling) are natural next steps to compare.
- The decision threshold is tuned on the test set; a separate validation set or cross-validation would give a less optimistic estimate.
- Add unit tests for the API and a Dockerfile for deployment.

## Author

**Maryem Soufiane** — [GitHub](https://github.com/maryemsoufiane)
