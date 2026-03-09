# FinTech AI Credit Risk Analyzer

A machine learning-based loan approval prediction system built using Python and Streamlit.

---

# Project Overview

This project simulates a simplified credit risk analysis system used by financial institutions to evaluate loan applications.
It predicts whether a loan is likely to be approved based on key applicant financial details.

The system uses machine learning models trained on a loan dataset and provides predictions through an interactive web application built with Streamlit.

---

# Features

* Data preprocessing and cleaning
* Handling missing values
* Feature engineering using Debt-to-Income ratio
* Logistic Regression model for loan prediction
* Random Forest model for comparison
* Model evaluation using accuracy, precision, recall, and F1-score
* Feature importance visualization
* Interactive web application using Streamlit
* Loan approval probability prediction
* Risk level classification (Low / Medium / High)

---

# Technologies Used

Python

Libraries used:

* pandas
* numpy
* scikit-learn
* matplotlib
* seaborn
* streamlit

---

# Dataset

The dataset used contains information about loan applicants including:

* Applicant Income
* Loan Amount
* Credit History
* Loan Status

This data is used to train machine learning models to learn patterns that influence loan approval.

---

# Machine Learning Workflow

1. Data Loading
2. Data Cleaning
3. Handling Missing Values
4. Feature Engineering (Debt-to-Income Ratio)
5. Model Training
6. Model Evaluation
7. Building a Web Application with Streamlit

---

# Models Used

Logistic Regression
Random Forest Classifier

These models were used to predict loan approval and compare performance.

---

# Model Evaluation Metrics

The models were evaluated using:

* Accuracy
* Precision
* Recall
* F1 Score
* Confusion Matrix

This helps assess how well the model performs on unseen data.

---

# Example Prediction

Input:

Applicant Income: 5000
Loan Amount: 150
Credit History: 1

Output:

Approval Probability: 82%
Risk Level: LOW

---

# How to Run the Project

## 1 Install Dependencies

Run the following command:

pip install -r requirements.txt

---

## 2 Run the Streamlit Application

streamlit run app.py

---

## 3 Open the Web App

Streamlit will automatically open the application in your browser.

Local URL:

http://localhost:8501

---

# Project Structure

CreditRiskProject

train.csv
main.py
app.py
requirements.txt
README.md

---

# Future Improvements

* Deploy the app online
* Add more financial features
* Improve model accuracy
* Add interactive visual dashboards
* Implement advanced credit scoring techniques

---

# Author

 B M Ruchith
