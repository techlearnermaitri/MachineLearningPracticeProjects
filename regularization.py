# Import Required Libraries

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.metrics import accuracy_score
from sklearn.linear_model import LogisticRegression

# 1. Load Dataset

df = pd.read_csv("data.csv")

# Display first 5 rows to understand structure
print(df.head())

# 2. Check Missing Values
print("\nMissing Values:")
print(df.isnull().sum())

# 3. Separate Features (X) and Target (y)
# Replace 'target_column' with your real target column
y = df['target_column']
X = df.drop('target_column', axis=1)

# 4. Identify Categorical & Numerical Columns

categorical_cols = X.select_dtypes(include=['object']).columns
numerical_cols = X.select_dtypes(exclude=['object']).columns

print("\nCategorical Columns:", list(categorical_cols))
print("Numerical Columns:", list(numerical_cols))

