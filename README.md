# Fraud Detection in Financial Transactions

Analysis of fraudulent credit card transactions using a combination 
of unsupervised anomaly detection and supervised classification — 
designed around how real-world fraud detection systems actually 
operate in banks and payment companies.

## Problem Statement
A payment company processes hundreds of thousands of transactions 
daily. Only 0.17% are fraudulent — but each missed fraud case 
represents direct financial loss, and each false alarm means 
a legitimate customer's transaction is blocked. The challenge 
is not just detecting fraud, but doing so precisely enough 
to be operationally useful without overwhelming investigators 
with false alarms.

## Dataset
**Credit Card Fraud Detection — Kaggle**
- 284,807 transactions over 2 days (European cardholders, 2013)
- 492 fraudulent transactions (0.1727% fraud rate)
- Class imbalance ratio: 577:1 — the most severe imbalance 
  across all projects in this portfolio
- Features V1-V28 are PCA-anonymised to protect cardholder privacy
- Only Time and Amount retain their original meaning
- Source: Machine Learning Group, Université Libre de Bruxelles

## Key Analytical Findings

**1. Fraud is a night-time phenomenon**
Fraud rate spikes to 10x the daily average between 1am–6am, 
peaking at 1.71% at 2am vs the overall average of 0.17%. 
This window coincides precisely with lowest legitimate 
transaction volume — when cardholders are asleep and 
monitoring teams are smallest.

**2. Fraud follows a two-speed amount pattern**
Fraudulent transactions show a bimodal distribution:
- Card testing micro-transactions (25th percentile: €1.00, 
  median: €9.25) — stolen cards verified with tiny amounts
- Larger cash-out transactions once cards are confirmed active
Legitimate transactions cluster predictably around everyday 
amounts (median €22, mean €88). A €1 transaction followed 
by €500+ within minutes is a detectable fraud signal.

**3. V14, V10, V4, V12, V17 are the strongest fraud signals**
EDA identified V3, V14, V17 as most statistically different 
between fraud and legitimate transactions. Feature importance 
from the trained model confirmed V14, V17, V3 as top predictors — 
validating that EDA findings were genuine predictive signals, 
not coincidental patterns.

## Methodology

### Why two different model types?
Standard classification models learn from labelled fraud examples — 
they recognise fraud that looks like past fraud. But fraudsters 
adapt. Isolation Forest (anomaly detection) learns what normal 
looks like and flags deviations — catching new fraud patterns 
that supervised models have never seen.

Using both together creates a more robust system than either alone.

### Two-layer detection architecture
**Layer 1 — Isolation Forest (wide net)**
Screens every transaction for statistical abnormality. 
Deliberately loose threshold to catch novel fraud patterns. 
No fraud labels required — purely unsupervised.

**Layer 2 — Random Forest (precision filter)**
Only scores transactions flagged by Layer 1. High precision 
reduces false alarms before they reach human investigators. 
Trained on historical fraud patterns for reliable classification.

This architecture mirrors how production fraud systems at 
Visa, Mastercard, and PayPal actually operate.

## Results

| Model | Recall | Precision | F1-Score | ROC-AUC |
|---|---|---|---|---|
| Isolation Forest | 0.337 | 0.311 | 0.324 | N/A |
| Logistic Regression | 0.918 | 0.061 | 0.114 | 0.972 |
| **Random Forest** | **0.786** | **0.906** | **0.842** | **0.957** |

Random Forest selected as final model — best Precision-Recall 
balance for operational deployment.

### In business terms (test set of 56,962 transactions)
- **77 fraudulent transactions correctly blocked**
- **Only 8 legitimate transactions incorrectly flagged**
- **21 fraudulent transactions missed**
- 91% of all fraud alerts are genuine — actionable for investigators

Isolation Forest caught 33/98 fraudsters with zero fraud labels 
— demonstrating the value of unsupervised detection for 
novel fraud patterns.

## Why Accuracy is Not Reported
A model predicting "legitimate" for every transaction achieves 
99.83% accuracy while catching zero fraudsters. Accuracy is 
actively misleading for 577:1 imbalanced data. This project 
uses Precision, Recall, F1-Score, ROC-AUC, and Average 
Precision — metrics designed for imbalanced classification.

## Ethical Considerations
Project addresses customer experience impact of false positives, 
PCI-DSS and GDPR compliance requirements, demographic bias 
risks in anomaly detection, fraudster adaptation and model 
drift, and the requirement for human oversight before 
permanent account actions. Full discussion in notebook.

## Tech Stack
Python · pandas · NumPy · scikit-learn (Isolation Forest, 
Random Forest, Logistic Regression) · Matplotlib · Seaborn · 
Jupyter Notebook

## Author
Astha Singh Kushwaha
[LinkedIn](https://linkedin.com/in/astha-singh-k) · 
[GitHub](https://github.com/AsthaSK)
