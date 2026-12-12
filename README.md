# Telecom Churn Checker

A machine learning web app that estimates how likely a telecom customer is to cancel their service, from 12 account, service and customer details.

The user enters the details in a Streamlit form and receives a churn probability with a risk band (lower, moderate or higher). The model is a gradient boosting classifier trained on 6,972 customers.

![Python](https://img.shields.io/badge/python-3.9%2B-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-gradient%20boosting-orange)
![Streamlit](https://img.shields.io/badge/app-Streamlit-red)

## Table of Contents

- [Features](#features)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Dataset](#dataset)
- [Methodology](#methodology)
- [Results](#results)
- [Limitations](#limitations)
- [Tech Stack](#tech-stack)


## Features

- Single-page form in three groups (account, services, customer): enter the details, press **Check churn risk**, read the result. Nothing about the result is shown until the user submits.
- Churn probability and a colour-coded risk band.
- The model trains automatically on first launch if no saved model is found, and retrains if the saved model is from an older version of the code.

## Project Structure

```
telecom-churn-checker/
├── app.py                       # Streamlit application
├── train.py                     # Model comparison, tuning, evaluation, saves the model
├── requirements.txt             # Python dependencies
├── src/
│   └── model.py                 # Data loading, preprocessing, pipeline, risk bands
├── data/
│   └── telecom_customers.csv    # 6,972 customers: 12 inputs and a churn label
└── models/                      # Created by train.py (model.joblib, metrics.json)
```

## Installation

Requires Python 3.9 or newer.

```bash
git clone https://github.com/Aditya-Sonwane/Telecom-Churn-Checker.git
cd telecom-churn-checker

python -m venv .venv
# Windows:  .venv\Scripts\activate
# Linux/macOS:  source .venv/bin/activate

pip install -r requirements.txt
```

## Usage

Train the model (about a minute), then start the app:

```bash
python train.py
streamlit run app.py
```

The app opens at `http://localhost:8501`. Running `train.py` first is optional: the app trains the model itself on first launch.

### Inputs

| Group | Fields |
|---|---|
| Account | Months with the company (1 – 72), contract, monthly bill ($18 – $119), payment method, paperless billing |
| Services | Internet service (DSL, fiber optic or none), online security, tech support, streaming TV |
| Customer | Senior citizen, has a partner, has dependents |

### Output

| Estimated probability of leaving | Risk band |
|---|---|
| Under 15% | Lower |
| 15% – 45% | Moderate |
| 45% or more | Higher |

## Dataset

Telco Customer Churn sample dataset (IBM): 7,043 customers of a fictional telecom company, 26.5% of whom left.

- 11 customers with no billing history (zero months) and 60 exact duplicate rows are removed, leaving 6,972.
- Total charges are excluded because they are the monthly bill multiplied by months with the company.
- Gender, phone-service details and customer identifiers are not used.
- This is a vendor sample dataset, so the patterns may not match a real operator.

## Methodology

1. **Split:** 80% training (5,577) / 20% test (1,395), stratified, `random_state=42`.
2. **Preprocessing:** numeric inputs are standardised where needed and categories are one-hot encoded, inside the scikit-learn pipeline so nothing leaks from validation or test data.
3. **Models compared:** logistic regression, random forest and histogram gradient boosting, each tuned with 5-fold stratified cross-validation scored by ROC AUC.
4. **Overfitting control:** among all settings within 0.002 AUC of the best, the one that fits the training data least is selected. This chose gradient boosting with shallow trees (`max_depth=2`, 200 iterations).
5. **Evaluation:** the test set is used once. The final model is refit on all customers for the app.

## Results

Cross-validation on the training data:

| Model | Training accuracy | CV accuracy | CV ROC AUC |
|---|---|---|---|
| Always answer "stays" | 73.6% | 73.6% | 0.500 |
| Unrestricted random forest | 99.8% | 77.8% | 0.811 |
| Logistic regression | 80.2% | 79.8% | 0.840 |
| Random forest (tuned) | 81.9% | 79.7% | 0.844 |
| **Gradient boosting (tuned)** | **81.0%** | **79.9%** | **0.846** |

The unrestricted forest memorises its training data (99.8%) yet does worse on new customers (77.8%). The selected model scores about 81% on training data and about 80% on new data, so it generalises.

Test set (1,395 customers):

| Metric | Value |
|---|---|
| Accuracy | 80.7% (always answering "stays" gives 73.5%) |
| ROC AUC | 0.851 |
| Share of leavers in the moderate or higher bands | 91.6% |
| Share of all customers in those bands | 55.1% |

How well the bands separate customers:

| Band | Share of customers | Actual churn rate |
|---|---|---|
| Lower | 44.9% | 5.0% |
| Moderate | 29.6% | 27.6% |
| Higher | 25.5% | 62.9% |

The simpler models are close (logistic regression has CV AUC 0.840), so most of the signal is in a few features such as contract type, months with the company and internet service.

## Limitations

- **Moderate accuracy.** About 80% accuracy against 73.5% for always answering "stays". Churn depends on factors not in the data, such as competitor offers.
- **Many flagged customers stay.** To catch 92% of leavers, the moderate and higher bands include 55% of all customers.
- **Sample data.** The dataset is a fictional company's sample, so it may not reflect a real operator or market.
- **Out-of-range inputs.** Tree models do not extrapolate; values far outside the ranges above give unreliable results.

## Tech Stack

Python, scikit-learn, pandas, NumPy, joblib, Streamlit.

