import pandas as pd

df = pd.read_parquet("train-00000-of-00001.parquet")
print(df.columns)  # See the actual field names

with open("natural-questions.txt", "w", encoding="utf-8") as f:
    for _, row in df.iterrows():
        f.write(f"Q: {row['query']}\nA: {row['answer']}\n\n")
