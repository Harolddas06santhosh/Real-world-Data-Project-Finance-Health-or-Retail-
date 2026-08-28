# Retail Sales Analysis and Prediction

## 1. Introduction

This project analyzes a real-world retail transaction dataset to identify sales patterns, top-performing products, important countries, and customer purchasing behavior.

The project also applies a machine learning model to predict daily sales.

---

## 2. Objectives

The main objectives of this project are:

- Clean and preprocess retail transaction data.
- Perform exploratory data analysis.
- Identify top-selling products.
- Analyze monthly sales trends.
- Identify countries with the highest sales.
- Analyze customer spending.
- Build a machine learning model for daily sales prediction.
- Evaluate the performance of the model.

---

## 3. Dataset

The project uses the Online Retail dataset.

The original dataset contains:

- 541,909 records
- 8 columns

Important columns include:

| Column | Description |
|---|---|
| InvoiceNo | Invoice number |
| StockCode | Product code |
| Description | Product description |
| Quantity | Number of products purchased |
| InvoiceDate | Date and time of transaction |
| UnitPrice | Price per unit |
| CustomerID | Customer identification number |
| Country | Customer's country |

---

## 4. Data Cleaning

The following preprocessing steps were performed:

### Missing Values

Rows without a CustomerID were removed.

### Cancelled Transactions

Invoices beginning with `C` were removed because they represent cancelled transactions.

### Invalid Values

Rows with:

- Quantity <= 0
- UnitPrice <= 0

were removed.

### Duplicate Records

Duplicate rows were removed.

### Total Sales

A new feature called `TotalSales` was created:

```text
TotalSales = Quantity × UnitPrice