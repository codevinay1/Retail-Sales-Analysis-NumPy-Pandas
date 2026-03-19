import pandas as pd
import numpy as np

# --- Q1: Load the dataset and display basic info ---
# Using the exact filename provided: 'retail_dataset .csv'
df = pd.read_csv('retail_dataset .csv')

print("--- Q1: Dataset Structure ---")
print("First 5 rows:")
print(df.head())
print("\nDataset Info:")
df.info()

# --- Q2: Inspect for missing values ---
print("\n--- Q2: Missing Values Analysis ---")
missing_per_column = df.isnull().sum()
total_missing = df.isnull().sum().sum()
print("Missing values per column:\n", missing_per_column)
print("Total missing values in dataset:", total_missing)

# --- Q3: Replace missing values in Quantity and Price ---
print("\n--- Q3: Filling Missing Numeric Values ---")
df['Quantity'] = df['Quantity'].fillna(df['Quantity'].mean())
df['Price'] = df['Price'].fillna(df['Price'].mean())
print("Missing values after filling Quantity/Price:\n", df[['Quantity', 'Price']].isnull().sum())

# --- Q4: Remove rows with missing Categorical values ---
print("\n--- Q4: Dropping Rows with Missing Categories/Regions ---")
# Only dropping rows where these specific columns are null
df.dropna(subset=['Product Category', 'Region'], inplace=True)
print(f"Dataset size after dropping rows: {len(df)}")

# --- Q5: Create Revenue column using NumPy ---
print("\n--- Q5: Creating Revenue Column ---")
# Revenue = Quantity * Price
df['Revenue'] = np.multiply(df['Quantity'].values, df['Price'].values)
print(df[['Product Category', 'Quantity', 'Price', 'Revenue']].head())

# --- Q6: Calculate total revenue using NumPy ---
print("\n--- Q6: Total Dataset Revenue ---")
total_revenue = np.sum(df['Revenue'].values)
print(f"Total Revenue generated: ${total_revenue:,.2f}")

# --- Q7: Group by Product Category ---
print("\n--- Q7: Revenue by Product Category ---")
category_revenue = df.groupby('Product Category')['Revenue'].sum()
print(category_revenue)

# --- Q8: Top 3 and Bottom 3 Categories ---
print("\n--- Q8: Top & Bottom Categories ---")
sorted_categories = category_revenue.sort_values(ascending=False)
print("Top 3 Categories by Revenue:\n", sorted_categories.head(3))
print("\nBottom 3 Categories by Revenue:\n", sorted_categories.tail(3))

# --- Q9: Group by Region (Highest/Lowest) ---
print("\n--- Q9: Revenue by Region ---")
region_revenue = df.groupby('Region')['Revenue'].sum()
print(region_revenue)
print(f"\nRegion with Highest Revenue: {region_revenue.idxmax()} (${region_revenue.max():,.2f})")
print(f"Region with Lowest Revenue: {region_revenue.idxmin()} (${region_revenue.min():,.2f})")

# --- Q10: Monthly Revenue and Statistics ---
print("\n--- Q10: Monthly Analysis & Stats ---")
# Convert Date to datetime format (handling DD-MM-YYYY format found in csv)
df['Date'] = pd.to_datetime(df['Date'], dayfirst=True)
df['Month'] = df['Date'].dt.month

monthly_revenue = df.groupby('Month')['Revenue'].sum()
print("Total Revenue by Month:\n", monthly_revenue)

# Statistics using NumPy
revenue_array = df['Revenue'].values
print("\n--- Revenue Statistics (NumPy) ---")
print(f"Mean Revenue:   {np.mean(revenue_array):.2f}")
print(f"Median Revenue: {np.median(revenue_array):.2f}")
print(f"Std Deviation:  {np.std(revenue_array):.2f}")