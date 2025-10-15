import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

def clean_currency_data(value):
    """Clean currency data by removing $ signs, commas, and converting to float"""
    if pd.isna(value) or value == '':
        return np.nan
    
    # Convert to string and clean
    value_str = str(value)
    # Remove $, commas, and quotes
    cleaned = value_str.replace('$', '').replace(',', '').replace('"', '').strip()
    
    try:
        return float(cleaned)
    except(ValueError, TypeError):
        return np.nan

def clean_employee_data(value):
    """Clean employee data by removing commas and converting to int"""
    if pd.isna(value) or value == '':
        return np.nan
    
    # Convert to string and clean
    value_str = str(value)
    # Remove commas and quotes
    cleaned = value_str.replace(',', '').replace('"', '').strip()
    
    try:
        return int(cleaned)
    except:
        return np.nan

# Load the data
print("Loading scraped company data...")
df = pd.read_csv('scraped_companies.csv')

print(f"Original data shape: {df.shape}")
print("\nFirst few rows:")
print(df.head())

# Remove the USD millions row if it exists
df = df[df['Rank'] != 'USD (in millions)']

# Clean and prepare the data
print("\nCleaning data...")

# Clean revenue data
df['Revenue_Clean'] = df['Revenue'].apply(clean_currency_data)

# Clean profit data
df['Profit_Clean'] = df['Profit'].apply(clean_currency_data)

# Clean employee data
df['Employees_Clean'] = df['Employees'].apply(clean_employee_data)

# Convert rank to numeric
df['Rank'] = pd.to_numeric(df['Rank'], errors='coerce')

# Remove rows with missing critical data
df_clean = df.dropna(subset=['Revenue_Clean', 'Profit_Clean', 'Employees_Clean'])

print(f"Clean data shape: {df_clean.shape}")
print(f"Removed {df.shape[0] - df_clean.shape[0]} rows with missing data")

# Display summary statistics
print("\nSummary Statistics:")
print(df_clean[['Revenue_Clean', 'Profit_Clean', 'Employees_Clean']].describe())

# Create visualizations
plt.figure(figsize=(15, 12))

# 1. Revenue vs Profit
plt.subplot(2, 3, 1)
plt.scatter(df_clean['Revenue_Clean'], df_clean['Profit_Clean'], alpha=0.7, color='blue')
plt.xlabel('Revenue (millions USD)')
plt.ylabel('Profit (millions USD)')
plt.title('Revenue vs Profit')
plt.grid(True, alpha=0.3)

# 2. Revenue vs Employees
plt.subplot(2, 3, 2)
plt.scatter(df_clean['Revenue_Clean'], df_clean['Employees_Clean'], alpha=0.7, color='green')
plt.xlabel('Revenue (millions USD)')
plt.ylabel('Number of Employees')
plt.title('Revenue vs Employees')
plt.grid(True, alpha=0.3)

# 3. Employees vs Profit
plt.subplot(2, 3, 3)
plt.scatter(df_clean['Employees_Clean'], df_clean['Profit_Clean'], alpha=0.7, color='red')
plt.xlabel('Number of Employees')
plt.ylabel('Profit (millions USD)')
plt.title('Employees vs Profit')
plt.grid(True, alpha=0.3)

# 4. Revenue distribution
plt.subplot(2, 3, 4)
plt.hist(df_clean['Revenue_Clean'], bins=15, alpha=0.7, color='skyblue', edgecolor='black')
plt.xlabel('Revenue (millions USD)')
plt.ylabel('Frequency')
plt.title('Revenue Distribution')
plt.grid(True, alpha=0.3)

# 5. Profit distribution
plt.subplot(2, 3, 5)
plt.hist(df_clean['Profit_Clean'], bins=15, alpha=0.7, color='lightgreen', edgecolor='black')
plt.xlabel('Profit (millions USD)')
plt.ylabel('Frequency')
plt.title('Profit Distribution')
plt.grid(True, alpha=0.3)

# 6. Correlation heatmap
plt.subplot(2, 3, 6)
corr_data = df_clean[['Revenue_Clean', 'Profit_Clean', 'Employees_Clean', 'Rank']].corr()
sns.heatmap(corr_data, annot=True, cmap='coolwarm', center=0, square=True)
plt.title('Correlation Matrix')

plt.tight_layout()
plt.savefig('company_data_analysis.png', dpi=300, bbox_inches='tight')
plt.show()

# Linear Regression Analysis
print("\n" + "="*60)
print("LINEAR REGRESSION ANALYSIS")
print("="*60)

# 1. Predict Profit from Revenue
print("\n1. PREDICTING PROFIT FROM REVENUE")
print("-"*40)

X1 = df_clean[['Revenue_Clean']]
y1 = df_clean['Profit_Clean']

# Split the data
X1_train, X1_test, y1_train, y1_test = train_test_split(X1, y1, test_size=0.2, random_state=42)

# Create and train the model
model1 = LinearRegression()
model1.fit(X1_train, y1_train)

# Make predictions
y1_pred = model1.predict(X1_test)

# Calculate metrics
mse1 = mean_squared_error(y1_test, y1_pred)
rmse1 = np.sqrt(mse1)
mae1 = mean_absolute_error(y1_test, y1_pred)
r2_1 = r2_score(y1_test, y1_pred)

print(f"Model Equation: Profit = {model1.intercept_:.2f} + {model1.coef_[0]:.4f} × Revenue")
print(f"R² Score: {r2_1:.4f} ({r2_1*100:.2f}% of variance explained)")
print(f"RMSE: ${rmse1:.2f} millions")
print(f"MAE: ${mae1:.2f} millions")

# 2. Predict Revenue from Employees
print("\n2. PREDICTING REVENUE FROM EMPLOYEES")
print("-"*40)

X2 = df_clean[['Employees_Clean']]
y2 = df_clean['Revenue_Clean']

X2_train, X2_test, y2_train, y2_test = train_test_split(X2, y2, test_size=0.2, random_state=42)

model2 = LinearRegression()
model2.fit(X2_train, y2_train)

y2_pred = model2.predict(X2_test)

mse2 = mean_squared_error(y2_test, y2_pred)
rmse2 = np.sqrt(mse2)
mae2 = mean_absolute_error(y2_test, y2_pred)
r2_2 = r2_score(y2_test, y2_pred)

print(f"Model Equation: Revenue = {model2.intercept_:.2f} + {model2.coef_[0]:.4f} × Employees")
print(f"R² Score: {r2_2:.4f} ({r2_2*100:.2f}% of variance explained)")
print(f"RMSE: ${rmse2:.2f} millions")
print(f"MAE: ${mae2:.2f} millions")

# 3. Multiple Linear Regression: Predict Profit from Revenue and Employees
print("\n3. MULTIPLE LINEAR REGRESSION: PREDICTING PROFIT")
print("-"*50)

X3 = df_clean[['Revenue_Clean', 'Employees_Clean']]
y3 = df_clean['Profit_Clean']

X3_train, X3_test, y3_train, y3_test = train_test_split(X3, y3, test_size=0.2, random_state=42)

# Scale the features for better performance
scaler = StandardScaler()
X3_train_scaled = scaler.fit_transform(X3_train)
X3_test_scaled = scaler.transform(X3_test)

model3 = LinearRegression()
model3.fit(X3_train_scaled, y3_train)

y3_pred = model3.predict(X3_test_scaled)

mse3 = mean_squared_error(y3_test, y3_pred)
rmse3 = np.sqrt(mse3)
mae3 = mean_absolute_error(y3_test, y3_pred)
r2_3 = r2_score(y3_test, y3_pred)

print(f"Multiple Regression R² Score: {r2_3:.4f} ({r2_3*100:.2f}% of variance explained)")
print(f"RMSE: ${rmse3:.2f} millions")
print(f"MAE: ${mae3:.2f} millions")

# Feature importance (coefficients)
feature_names = ['Revenue (scaled)', 'Employees (scaled)']
coefficients = model3.coef_
print("\nFeature Importance (Coefficients):")
for name, coef in zip(feature_names, coefficients):
    print(f"  {name}: {coef:.4f}")

# Create prediction plots
plt.figure(figsize=(15, 5))

# Plot 1: Actual vs Predicted Profit (Revenue model)
plt.subplot(1, 3, 1)
plt.scatter(y1_test, y1_pred, alpha=0.7)
plt.plot([y1_test.min(), y1_test.max()], [y1_test.min(), y1_test.max()], 'r--', lw=2)
plt.xlabel('Actual Profit')
plt.ylabel('Predicted Profit')
plt.title(f'Revenue → Profit\nR² = {r2_1:.3f}')
plt.grid(True, alpha=0.3)

# Plot 2: Actual vs Predicted Revenue (Employee model)
plt.subplot(1, 3, 2)
plt.scatter(y2_test, y2_pred, alpha=0.7, color='green')
plt.plot([y2_test.min(), y2_test.max()], [y2_test.min(), y2_test.max()], 'r--', lw=2)
plt.xlabel('Actual Revenue')
plt.ylabel('Predicted Revenue')
plt.title(f'Employees → Revenue\nR² = {r2_2:.3f}')
plt.grid(True, alpha=0.3)

# Plot 3: Actual vs Predicted Profit (Multiple regression)
plt.subplot(1, 3, 3)
plt.scatter(y3_test, y3_pred, alpha=0.7, color='purple')
plt.plot([y3_test.min(), y3_test.max()], [y3_test.min(), y3_test.max()], 'r--', lw=2)
plt.xlabel('Actual Profit')
plt.ylabel('Predicted Profit')
plt.title(f'Multiple Regression → Profit\nR² = {r2_3:.3f}')
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('regression_predictions.png', dpi=300, bbox_inches='tight')
plt.show()

# Make some example predictions
print("\n" + "="*60)
print("EXAMPLE PREDICTIONS")
print("="*60)

print("\nExample 1: If a company has $500,000 million revenue, predicted profit:")
example_revenue = np.array([[500000]])
example_profit = model1.predict(example_revenue)
print(f"Predicted Profit: ${example_profit[0]:.2f} millions")

print("\nExample 2: If a company has 1,000,000 employees, predicted revenue:")
example_employees = np.array([[1000000]])
example_revenue_pred = model2.predict(example_employees)
print(f"Predicted Revenue: ${example_revenue_pred[0]:.2f} millions")

print("\nExample 3: Company with $400,000M revenue and 500,000 employees:")
example_features = scaler.transform([[400000, 500000]])
example_profit_multi = model3.predict(example_features)
print(f"Predicted Profit (Multiple Regression): ${example_profit_multi[0]:.2f} millions")

print("\n" + "="*60)
print("ANALYSIS COMPLETE!")
print("Check the generated plots: company_data_analysis.png and regression_predictions.png")
print("="*60)
