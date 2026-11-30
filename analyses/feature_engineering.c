# FEATURE ENGINEERING AND EDA - SALES INSIGHTS

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


# -------------------------------------------------
# 1. LOAD DATASET
# -------------------------------------------------

final_df = pd.read_csv("sales_insights_merged.csv")

print("Dataset Loaded Successfully")
print(final_df.head())


# -------------------------------------------------
# 2. FUNCTION FOR AVERAGE PRICE PER ITEM
# -------------------------------------------------

def calculate_avg_price(sales, quantity):

    if quantity == 0:
        return 0

    return sales / quantity


final_df["Avg_Price_Per_Item"] = final_df.apply(
    lambda row: calculate_avg_price(
        row["Sales_Amount"],
        row["Quantity"]
    ),
    axis=1
)


# -------------------------------------------------
# 3. FUNCTION FOR PROFIT PERCENTAGE
# -------------------------------------------------

def calculate_profit_percentage(profit, sales):

    if sales == 0:
        return 0

    return (profit / sales) * 100


final_df["Profit_Percentage"] = final_df.apply(
    lambda row: calculate_profit_percentage(
        row["Profit"],
        row["Sales_Amount"]
    ),
    axis=1
)


# -------------------------------------------------
# 4. FUNCTION TO CALCULATE MEDIAN
# -------------------------------------------------

def calculate_median(values):

    values = sorted(values)

    n = len(values)

    if n % 2 == 0:

        middle1 = values[n // 2 - 1]
        middle2 = values[n // 2]

        median = (middle1 + middle2) / 2

    else:

        median = values[n // 2]

    return median


median_sales = calculate_median(
    final_df["Sales_Amount"].tolist()
)

print("\nMedian Sales Amount:", median_sales)


# -------------------------------------------------
# 5. CREATE HIGH SALES FEATURE
# -------------------------------------------------

def check_high_sales(sales, median):

    if sales > median:
        return 1

    else:
        return 0


final_df["High_Sales"] = final_df["Sales_Amount"].apply(
    lambda sales: check_high_sales(
        sales,
        median_sales
    )
)


# -------------------------------------------------
# 6. DISPLAY NEW FEATURES
# -------------------------------------------------

print("\nNewly Created Features:")

print(
    final_df[
        [
            "Avg_Price_Per_Item",
            "Profit_Percentage",
            "High_Sales"
        ]
    ].head()
)


# -------------------------------------------------
# 7. STATISTICAL SUMMARY
# -------------------------------------------------

print("\nStatistical Summary:")

print(final_df.describe())


# -------------------------------------------------
# 8. SALES AMOUNT DISTRIBUTION
# -------------------------------------------------

plt.hist(
    final_df["Sales_Amount"],
    bins=15,
    edgecolor="black"
)

plt.xlabel("Sales Amount")
plt.ylabel("Frequency")
plt.title("Distribution of Sales Amount")

plt.show()


# -------------------------------------------------
# 9. SALES AMOUNT VS HIGH SALES
# -------------------------------------------------

low_sales = final_df[
    final_df["High_Sales"] == 0
]["Sales_Amount"]

high_sales = final_df[
    final_df["High_Sales"] == 1
]["Sales_Amount"]


plt.boxplot(
    [low_sales, high_sales],
    labels=["Low Sales", "High Sales"]
)

plt.xlabel("Sales Category")
plt.ylabel("Sales Amount")
plt.title("Sales Amount vs High Sales")

plt.show()


# -------------------------------------------------
# 10. FUNCTION TO CALCULATE CORRELATION
# -------------------------------------------------

def calculate_correlation(x, y):

    x_mean = sum(x) / len(x)
    y_mean = sum(y) / len(y)

    numerator = 0
    x_square = 0
    y_square = 0

    for i in range(len(x)):

        x_diff = x[i] - x_mean
        y_diff = y[i] - y_mean

        numerator = numerator + (x_diff * y_diff)

        x_square = x_square + (x_diff ** 2)
        y_square = y_square + (y_diff ** 2)

    denominator = (x_square * y_square) ** 0.5

    if denominator == 0:
        return 0

    return numerator / denominator


# -------------------------------------------------
# 11. CREATE CORRELATION MATRIX MANUALLY
# -------------------------------------------------

numeric_df = final_df.select_dtypes(include="number")

columns = numeric_df.columns

correlation_matrix = []


for col1 in columns:

    row = []

    for col2 in columns:

        correlation = calculate_correlation(
            numeric_df[col1].tolist(),
            numeric_df[col2].tolist()
        )

        row.append(correlation)

    correlation_matrix.append(row)


# Convert result into DataFrame only for easy display

correlation_df = pd.DataFrame(
    correlation_matrix,
    index=columns,
    columns=columns
)

print("\nCorrelation Matrix:")

print(correlation_df)


# -------------------------------------------------
# 12. CORRELATION HEATMAP USING MATPLOTLIB
# -------------------------------------------------

plt.figure(figsize=(14, 10))

plt.imshow(
    correlation_df,
    cmap="coolwarm",
    vmin=-1,
    vmax=1
)

plt.colorbar(label="Correlation")

plt.xticks(
    range(len(columns)),
    columns,
    rotation=90
)

plt.yticks(
    range(len(columns)),
    columns
)

plt.title("Correlation Heatmap")

plt.tight_layout()

plt.show()


print("\nFeature Engineering and EDA Completed Successfully!")