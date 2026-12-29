import pandas as pd
from sklearn.model_selection import train_test_split

df = pd.read_csv("data/SBAnational.csv", low_memory=False).dropna(subset=["MIS_Status"])
small, _ = train_test_split(df, train_size=30000, stratify=df["MIS_Status"], random_state=42)
small.to_csv("data/loan_small.csv", index=False)
print(small.shape)
