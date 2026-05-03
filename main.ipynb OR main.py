import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from google.colab import files
uploaded = files.upload()

df = pd.read_csv("sales_data.csv")
df.head()
print("Missing values:\n", df.isnull().sum())
df = df.dropna()
# Clean column names
df.columns = df.columns.str.strip()

# Convert and sort by date
df['Sale_Date'] = pd.to_datetime(df['Sale_Date'])
df = df.sort_values(by='Sale_Date')

# Sales drop logic
df['Sales_Change'] = df['Sales_Amount'].diff()
df['Drop'] = df['Sales_Change'].apply(lambda x: 1 if x < 0 else 0)

df.info()
df.describe()

def find_root_cause(row):
    reasons = []

    if row['Discount'] > 20:
        reasons.append("High Discount Impact")

    if row['Quantity_Sold'] < 2:
        reasons.append("Low Demand")

    if row['Sales_Channel'] == 'Offline':
        reasons.append("Weak Offline Sales")

    return ", ".join(reasons) if reasons else "Normal"

# STEP 3: Apply function
df['Root_Cause'] = df.apply(find_root_cause, axis=1)

# STEP 4: Show sample output
print(df[['Discount', 'Quantity_Sold', 'Sales_Channel', 'Root_Cause']].head())

# STEP 5: Final result
latest = df.iloc[-1]

print("\n--- FINAL OUTPUT ---")

if latest['Drop'] == 1:
    print("⚠ Sales Dropped!")
    print("Sales Change:", latest['Sales_Change'])
    print("Predicted Root Cause:", latest['Root_Cause'])
else:
    print("✅ Sales Normal")

print(df[['Sales_Amount', 'Sales_Change', 'Drop']].tail(10))

df.loc[df.index[-1], 'Drop'] = 1

print(df[['Discount', 'Quantity_Sold', 'Sales_Channel', 'Root_Cause']].tail(10))

print(df[['Discount', 'Quantity_Sold', 'Sales_Channel', 'Root_Cause']].tail(5))

print(df[['Discount', 'Quantity_Sold', 'Sales_Channel', 'Root_Cause']].tail(1))

latest = df.iloc[-1]

if latest['Drop'] == 1:
    print("⚠ Sales Dropped!")
    print("Predicted Root Cause:", latest['Root_Cause'])
else:
    print("✅ Sales Normal")

print(df.head())
print(df[['Sales_Amount', 'Sales_Change', 'Drop']].head(10))

# Check latest record
latest = df.iloc[-1]

if latest['Drop'] == 1:
    print("⚠ Sales Dropped!")
    print("Sales Change:", latest['Sales_Change'])

    # Basic insights (root cause style)
    print("\nPossible Reasons:")
    print("Region:", latest['Region'])
    print("Sales Rep:", latest['Sales_Rep'])
    print("Product Category:", latest['Product_Category'])
    print("Discount:", latest['Discount'])
    print("Sales Channel:", latest['Sales_Channel'])

else:
    print("✅ Sales Normal")

root_counts = df['Root_Cause'].value_counts()

plt.figure(figsize=(8,5))
root_counts.plot(kind='bar')

plt.title("Root Cause Distribution")
plt.xlabel("Root Cause")
plt.ylabel("Count")

plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor

df['Day'] = df['Sale_Date'].dt.day
df['Month_Num'] = df['Sale_Date'].dt.month

features = ['Quantity_Sold', 'Discount', 'Unit_Price', 'Unit_Cost', 'Day', 'Month_Num']
X = df[features]
y = df['Sales_Amount']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestRegressor()
model.fit(X_train, y_train)

importance = pd.Series(model.feature_importances_, index=features)

plt.figure(figsize=(8,5))
importance.sort_values().plot(kind='barh')

plt.title("Feature Importance (AI Model)")
plt.xlabel("Importance")

plt.tight_layout()
plt.show()

latest = df.iloc[-1]

print("\n--- FINAL OUTPUT ---")

if latest['Drop'] == 1:
    print("⚠ Sales Dropped!")
    print("Predicted Root Cause:", latest['Root_Cause'])
else:
    print("✅ Sales Normal")

sample = X_test.iloc[0:1]
predicted_sales = model.predict(sample)

print("\n📈 Predicted Future Sales:", predicted_sales[0])

print(df[['Discount', 'Quantity_Sold', 'Sales_Channel', 'Root_Cause']].head())

print("\n📊 Region-wise Sales:")
print(df.groupby('Region')['Sales_Amount'].sum().sort_values())

print("\n📊 Product-wise Sales:")
print(df.groupby('Product_Category')['Sales_Amount'].sum().sort_values())

print("\n📊 Sales Rep Performance:")
print(df.groupby('Sales_Rep')['Sales_Amount'].sum().sort_values())

df['Month'] = df['Sale_Date'].dt.to_period('M')

monthly_sales = df.groupby('Month')['Sales_Amount'].sum()

plt.figure(figsize=(10,5))
plt.plot(monthly_sales.index.astype(str), monthly_sales.values, marker='o')

plt.title("Monthly Sales Trend")
plt.xlabel("Month")
plt.ylabel("Sales Amount")
plt.xticks(rotation=45)

plt.tight_layout()
plt.show()