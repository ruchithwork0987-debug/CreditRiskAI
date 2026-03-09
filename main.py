import pandas as pd
import sklearn

#Printing 5 rows of the dataset
df = pd.read_csv("train.csv")
print(df.head())

#Understanding the Dataset Structure
print(df.shape)
print('\nColumn names:')
print(df.columns)
print(df.info())

#Checking Missing Values
print('\nMissing values ;')
print(df.isnull().sum())

# Handlin Missing Values 
df["LoanAmount"].fillna(df["LoanAmount"].mean())
df["Credit_History"].fillna(df["Credit_History"].mode()[0])

#Convert Loan Status to Numbers
df["Loan_Status"] = df["Loan_Status"].map({"Y":1, "N":0})

#Separate Features and Target
X = df[["ApplicantIncome", "LoanAmount", "Credit_History"]]
y = df["Loan_Status"]

#removing missing rows 
X = X.dropna()
y = y.loc[X.index]

#Split Training and Testing Data
from sklearn.model_selection import train_test_split

#Split Training and Testing Data
X_train,X_test,y_train,y_test = train_test_split(
    X,y, test_size=0.2, random_state=42
)

#Train First ML model
from sklearn.linear_model import LogisticRegression
model = LogisticRegression()
model.fit(X_train,y_train)
predictions = model.predict(X_test)
from sklearn.metrics import accuracy_score
accuracy = accuracy_score(y_test, predictions)
print("Mode Accuracy", accuracy)

# Confusion Matrix(THis is used to evaluate the perfmance of ML by comparing 
#predict ed labels against actual ground truth  )
# Here we are using for banks nee to know True approvals and False Approvals

from sklearn.metrics import confusion_matrix
cm = confusion_matrix(y_test, predictions)

print("Confusion Matrix:")
print(cm)

#Confusion Matrix:
#[[12 15]
# [ 2 80]] this means that 12 Correclty Rejected loans
#80 are correctly approved loans 
#15 are wrongly approved 
#2 are wrongly rejected 

#Classification Report 

from sklearn.metrics import classification_report
print(classification_report(y_test, predictions))

# rejection call need to be imporved 

#Random Forest Model

from sklearn.ensemble import RandomForestClassifier
rf_model = RandomForestClassifier()
rf_model.fit(X_train, y_train)
rf_predictions = rf_model.predict(X_test)
rf_accuracy = accuracy_score(y_test, rf_predictions)
print("Random Forest Accuracy", rf_accuracy)

#Feature Importances 
import matplotlib.pyplot as plt
importance = rf_model.feature_importances_
features= X.columns
plt.bar(features, importance)
plt.title("Feature Importance")
plt.xlabel("Features")
plt.ylabel("Importance")
plt.show()