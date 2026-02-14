# Customer Support Message Classifier

This project is a **text classification system** that categorizes customer support messages into **Billing**, **Technical**, or **Account**.  

It uses **TF-IDF** for feature extraction and **Logistic Regression** for classification, and highlights the **top keywords influencing each prediction**.  

The model is trained on a subset of the Kaggle dataset: [Customer Support on Twitter](https://www.kaggle.com/datasets/thoughtvector/customer-support-on-twitter).  

**How to run:**  
1. Install Python 3.x and required libraries:  
```bash
pip install pandas scikit-learn numpy
exammples:
Enter message: I can't log into my account
PREDICTED CATEGORY: Account
INFLUENTIAL KEYWORDS: account, login, password

Enter message: My invoice shows an extra charge
PREDICTED CATEGORY: Billing
INFLUENTIAL KEYWORDS: invoice, charge, payment

Enter message: The app keeps crashing when I open it
PREDICTED CATEGORY: Technical
INFLUENTIAL KEYWORDS: crashing, app, error
