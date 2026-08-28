import matplotlib.pyplot as plt
import pandas as pd

# Load the dataset
df = pd.read_excel("dataset/Online Retail.xlsx")

# Display original shape
print("Original dataset shape:", df.shape)

# Check missing values
print("\nMissing values:")
print(df.isnull().sum())

# Remove rows with missing CustomerID
df = df.dropna(subset=["CustomerID"])

# Remove cancelled transactions
df = df[~df["InvoiceNo"].astype(str).str.startswith("C")]

# Remove invalid quantities and prices
df = df[df["Quantity"] > 0]
df = df[df["UnitPrice"] > 0]

# Create TotalSales column
df["TotalSales"] = df["Quantity"] * df["UnitPrice"]

# Remove duplicate rows
df = df.drop_duplicates()

# Display cleaned dataset information
print("\nCleaned dataset shape:", df.shape)

print("\nCleaned dataset:")
print(df.head())

print("\nRemaining missing values:")
print(df.isnull().sum())

# =========================
# EDA - Sales Analysis
# =========================

# 1. Total Sales
total_sales = df["TotalSales"].sum()
print("\nTotal Sales:", total_sales)

# 2. Top 10 Products by Sales
top_products = (
    df.groupby("Description")["TotalSales"]
    .sum()
    .sort_values(ascending=False)
    .head(10)
)

print("\nTop 10 Products by Sales:")
print(top_products)

# Plot Top 10 Products
plt.figure(figsize=(10, 6))
top_products.sort_values().plot(kind="barh")
plt.title("Top 10 Products by Sales")
plt.xlabel("Total Sales")
plt.ylabel("Product")
plt.tight_layout()
plt.savefig("graphs/top_10_products.png")
plt.show()
# =========================
# Monthly Sales Trend
# =========================

# Convert InvoiceDate to datetime
df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])

# Create Month column
df["Month"] = df["InvoiceDate"].dt.to_period("M")

# Calculate monthly sales
monthly_sales = df.groupby("Month")["TotalSales"].sum()

print("\nMonthly Sales:")
print(monthly_sales)

# Plot monthly sales
plt.figure(figsize=(12, 6))
monthly_sales.plot(kind="line", marker="o")

plt.title("Monthly Sales Trend")
plt.xlabel("Month")
plt.ylabel("Total Sales")
plt.xticks(rotation=45)
plt.grid(True)
plt.tight_layout()

plt.savefig("graphs/monthly_sales_trend.png")
plt.show()
# =========================
# Sales by Country
# =========================

country_sales = (
    df.groupby("Country")["TotalSales"]
    .sum()
    .sort_values(ascending=False)
    .head(10)
)

print("\nTop 10 Countries by Sales:")
print(country_sales)

# Plot
plt.figure(figsize=(10, 6))
country_sales.sort_values().plot(kind="barh")

plt.title("Top 10 Countries by Sales")
plt.xlabel("Total Sales")
plt.ylabel("Country")
plt.tight_layout()

plt.savefig("graphs/top_10_countries.png")
plt.show()
# =========================
# Machine Learning - Sales Prediction
# =========================

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

# Create daily sales
daily_sales = (
    df.groupby(df["InvoiceDate"].dt.date)["TotalSales"]
    .sum()
    .reset_index()
)

# Rename columns
daily_sales.columns = ["Date", "TotalSales"]

# Convert Date to datetime
daily_sales["Date"] = pd.to_datetime(daily_sales["Date"])

# Create time-based features
daily_sales["Year"] = daily_sales["Date"].dt.year
daily_sales["Month"] = daily_sales["Date"].dt.month
daily_sales["Day"] = daily_sales["Date"].dt.day
daily_sales["DayOfWeek"] = daily_sales["Date"].dt.dayofweek

# Features and target
X = daily_sales[["Year", "Month", "Day", "DayOfWeek"]]
y = daily_sales["TotalSales"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Create model
model = LinearRegression()

# Train model
model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)

# Evaluate model
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print("\n=========================")
print("Machine Learning Results")
print("=========================")
print("MAE :", mae)
print("RMSE:", rmse)
print("R2 Score:", r2)
# =========================
# Actual vs Predicted Sales
# =========================

plt.figure(figsize=(10, 6))

plt.plot(
    range(len(y_test)),
    y_test.values,
    label="Actual Sales"
)

plt.plot(
    range(len(y_pred)),
    y_pred,
    label="Predicted Sales"
)

plt.title("Actual vs Predicted Daily Sales")
plt.xlabel("Test Data Points")
plt.ylabel("Sales")
plt.legend()
plt.tight_layout()

plt.savefig("graphs/actual_vs_predicted.png")
plt.show()