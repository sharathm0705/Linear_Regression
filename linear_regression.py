# linear_regression.py
"""
Linear Regression Module
Demonstrates data cleaning, drop duplicates/nulls, categorical feature factorizing, and housing price prediction using Scikit-Learn LinearRegression.
"""

import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# Load Dataset using path relative to script location
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(BASE_DIR, "dataset_2.csv")

df = pd.read_csv(DATASET_PATH)

# Data Cleaning
df.dropna(inplace=True)
df.drop_duplicates(inplace=True)

# Standardize Types
df['Price'] = df['Price'].astype(int)
df['Area_SqFt'] = df['Area_SqFt'].astype(float)
df['Location'] = df['Location'].apply(lambda x: str(x).capitalize())

# Encode Categorical Features
df['Location'] = pd.factorize(df['Location'])[0]
df['Street_Type'] = pd.factorize(df['Street_Type'])[0]
df['Furnishing'] = pd.factorize(df['Furnishing'])[0]
df['Property_Type'] = pd.factorize(df['Property_Type'])[0]
df['Has_Pool'] = pd.factorize(df['Has_Pool'])[0]

# Features and Target selection
X = df[['Area_SqFt', 'Rooms', 'Build_Year', 'Location',
        'Street_Type', 'Furnishing', 'Property_Type', 'Has_Pool']]
Y = df['Price']

# Model Initialization and Training
ml_model = LinearRegression()
ml_model.fit(X, Y)

# Sample Prediction
sample_input = [[3054.07, 6, 1989, 7, 4, 2, 1, 0]]
predicted_price = ml_model.predict(sample_input)

print(f"Predicted House Price for sample input {sample_input[0]}:")
print(f"${predicted_price[0]:,.2f}")
