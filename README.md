# Credit Default Risk Assessment

## Project Overview

This machine learning application estimates the likelihood
of a borrower defaulting on their next repayment.

The project was developed using the UCI Default of Credit
Card Clients dataset.

## Machine Learning Model

- Algorithm: Gradient Boosting Classifier
- Number of estimators: 150
- Learning rate: 0.1
- Maximum depth: 3
- Classification threshold: 0.25
- Primary evaluation metric: Recall
- Number of input features: 23

## Final Test Performance

| Metric | Result |

| Accuracy | 78.11% |
| Precision | 50.46% |
| Recall | 60.34% |
| F1-score | 54.96% |
| ROC-AUC | 0.7838 |

## Application Features

- Borrower demographic and financial information
- Six months of repayment history
- Six months of bill statement amounts
- Six months of previous payment amounts
- Estimated default probability
- Binary default risk classification
- Model performance information

## Running the Application Locally

Use Python 3.12 and install the required dependencies:

    pip install -r requirements.txt

Launch the application:

    python -m streamlit run app.py

## Project Files

- app.py: Streamlit application
- credit_risk_model.pkl: Trained preprocessing and prediction pipeline
- requirements.txt: Required Python libraries
- README.md: Project documentation

## Limitations and Responsible Use

The model was trained on historical Taiwanese credit card
data from 2005 and has not been validated for Ghanaian
microfinance borrowers.

A fairness audit identified differences in model performance
across demographic groups. Fairness mitigation was proposed
but has not been implemented in the deployed model.

The estimated probabilities have not been separately calibrated.

This application is an academic prototype intended for
decision support, not automatic credit approval or rejection.

## Accessing the deployed aaplication
https://credit-default-risk-assessment.streamlit.app/
