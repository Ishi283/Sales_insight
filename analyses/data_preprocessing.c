# DATA PREPROCESSING - SALES INSIGHTS

import pandas as pd
import numpy as np
from google.colab import files


# -------------------------------------------------
# 1. LOAD DATASET
# -------------------------------------------------

uploaded = files.upload()

df = pd.read_excel(
    'sales_insight_raw_data_100_with_missing_values.xlsx'
)

print("Original Dataset:")
print(df.head())

print("\nShape:", df.shape)


# -------------------------------------------------
# 2. CHECK MISSING VALUES
# -------------------------------------------------

print("\nMissing Values:")
print(df.isnull().sum())


# -------------------------------------------------
# 3. FUNCTION TO FILL NUMERICAL MISSING VALUES
# -------------------------------------------------

def fill_numerical(df, columns):

    for col in columns:

        median_value = df[col].median()

        df[col] = df[col].fillna(median_value)

    return df


# -------------------------------------------------
# 4. FUNCTION TO FILL CATEGORICAL MISSING VALUES
# -------------------------------------------------

def fill_categorical(df, columns):

    for col in columns:

        mode_value = df[col].mode()[0]

        df[col] = df[col].fillna(mode_value)

    return df


num_cols = [
    'Customer_Age',
    'Discount_Percent',
    'Marketing_Spend',
    'Customer_Rating',
    'Delivery_Days'
]

cat_cols = [
    'Customer_Type',
    'City',
    'Payment_Method'
]


df = fill_numerical(df, num_cols)

df = fill_categorical(df, cat_cols)


# -------------------------------------------------
# 5. REMOVE DUPLICATES
# -------------------------------------------------

print("\nNumber of Duplicates:")
print(df.duplicated().sum())

df = df.drop_duplicates()


# -------------------------------------------------
# 6. CONVERT DATE
# -------------------------------------------------

df['Date'] = pd.to_datetime(df['Date'])


# -------------------------------------------------
# 7. CHECK INVALID VALUES
# -------------------------------------------------

print("\nInvalid Ages:",
      (df['Customer_Age'] <= 0).sum())

print("Invalid Quantity:",
      (df['Quantity'] <= 0).sum())

print("Invalid Discount:",
      ((df['Discount_Percent'] < 0) |
       (df['Discount_Percent'] > 100)).sum())


# -------------------------------------------------
# 8. FUNCTION FOR OUTLIER DETECTION AND CAPPING
# -------------------------------------------------

def handle_outliers(df, column):

    # Find Q1 and Q3
    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)

    # Calculate IQR
    IQR = Q3 - Q1

    # Calculate limits
    lower_limit = Q1 - (1.5 * IQR)
    upper_limit = Q3 + (1.5 * IQR)

    # Count outliers
    outliers = (
        (df[column] < lower_limit) |
        (df[column] > upper_limit)
    ).sum()

    print(column, "Outliers:", outliers)

    # Cap the outliers manually
    df.loc[df[column] < lower_limit, column] = lower_limit

    df.loc[df[column] > upper_limit, column] = upper_limit

    return df


outlier_cols = [
    'Unit_Price',
    'Quantity',
    'Marketing_Spend',
    'Delivery_Days'
]


for col in outlier_cols:

    df = handle_outliers(df, col)


# -------------------------------------------------
# 9. CATEGORICAL ENCODING
# -------------------------------------------------

# Convert categorical values into 0 and 1 columns

encoding_cols = [
    'Customer_Type',
    'City',
    'Region',
    'Product_Category',
    'Payment_Method'
]

df_encoded = pd.get_dummies(
    df,
    columns=encoding_cols,
    dtype=int
)


# -------------------------------------------------
# 10. FUNCTION FOR FEATURE SCALING
# -------------------------------------------------

def standardize(df, columns):

    for col in columns:

        # Calculate mean manually
        mean_value = df[col].mean()

        # Calculate standard deviation manually
        std_value = df[col].std()

        # Z-score formula
        df[col] = (
            df[col] - mean_value
        ) / std_value

    return df


scale_cols = [
    'Customer_Age',
    'Unit_Price',
    'Quantity',
    'Discount_Percent',
    'Cost_Per_Unit',
    'Marketing_Spend',
    'Customer_Rating',
    'Delivery_Days'
]


df_scaled = df_encoded.copy()

df_scaled = standardize(
    df_scaled,
    scale_cols
)


# -------------------------------------------------
# 11. DISPLAY FINAL RESULTS
# -------------------------------------------------

print("\nCleaned Dataset:")
print(df.head())


print("\nMissing Values After Cleaning:")
print(df.isnull().sum().sum())


print("\nFinal Dataset Shape:")
print(df.shape)

print("\nEncoded Dataset Shape:")
print(df_encoded.shape)

print("\nScaled Dataset Shape:")
print(df_scaled.shape)


# -------------------------------------------------
# 12. SAVE FILES
# -------------------------------------------------

df.to_csv(
    'sales_insights_cleaned.csv',
    index=False
)

df_encoded.to_csv(
    'sales_insights_encoded.csv',
    index=False
)

df_scaled.to_csv(
    'sales_insights_scaled.csv',
    index=False
)


files.download(
    'sales_insights_cleaned.csv'
)

print("\nData Preprocessing Completed Successfully!")