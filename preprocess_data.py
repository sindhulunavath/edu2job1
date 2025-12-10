import pandas as pd
from sklearn.preprocessing import StandardScaler

# 1️⃣ Load your dataset
df = pd.read_excel("Edu2Job_dataset.xlsx")   # put your dataset name here

# 2️⃣ Check your data
print("Before Preprocessing:")
print(df.head())

# 3️⃣ Select numeric columns for scaling
numeric_columns = ['CGPA', 'Years of Experience']   # ✅ Corrected column name

# 4️⃣ Apply mean-standard deviation scaling
scaler = StandardScaler()
df[numeric_columns] = scaler.fit_transform(df[numeric_columns])

# 5️⃣ Save the preprocessed dataset
df.to_excel("Edu2Job_scaled.xlsx", index=False)

print("\nAfter Scaling:")
print(df.head())
print("\nPreprocessed file saved as 'Edu2Job_scaled.xlsx'")
