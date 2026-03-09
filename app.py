import streamlit as st 
import pandas as pd
from sklearn.linear_model import LogisticRegression 

#Load dataset
df =pd.read_csv("train.csv")

#Select features
df = df[["ApplicantIncome", "LoanAmount", "Credit_History", "Loan_Status"]]

#Handle missing values 
df["LoanAmount"] = df["LoanAmount"].fillna(df["LoanAmount"].mean())
df["Credit_History"] = df["Credit_History"].fillna(df["Credit_History"].mode()[0])
##Replace zero income with small value to avoid division error
df["ApplicantIncome"] = df["ApplicantIncome"].replace(0,1)

df["Debt_to_Income"] = df["LoanAmount"] / df["ApplicantIncome"]

df = df.dropna()
#Convert target variable 
df["Loan_Status"] = df["Loan_Status"].map({"Y":1,"N":0})

#Features and Target
X = df[["ApplicantIncome","LoanAmount","Credit_History","Debt_to_Income"]]

y = df["Loan_Status"]

#Model Training 
model = LogisticRegression()
model.fit(X,y)

#App titlee 
st.title("LOAN APPROVAL PREDICTOR")
st.subheader("Predict loan Approval probability using ML by B M Ruchith")
st.write("Enter Applicant details to predict loan approval.")

#User input 
income= st.number_input("Applicant Income")
loan = st.number_input("Loan Amount")
credit = st.selectbox("Credit_History", [0,1])

#Prediction button 
if st.button("Predict"):
    debt_to_income = loan/income
    input_data = [[income, loan, credit, debt_to_income]]
    if income ==0:
        st.error("Income cannot be zero")
    else:
        debt_to_income = loan/income
    prediction = model.predict(input_data)
    probability = model.predict_proba(input_data)
    approval_prob = probability[0][1]

    st.write("Approval Probabililty:", round(approval_prob*100, 2),"%")

    if approval_prob > 0.75:
        st.success("Risk level: LOW")
    elif approval_prob > 0.5:
        st.warning("Risk Level: MEDIUM")
    else: 
        st.error("Risk level : HIGH")