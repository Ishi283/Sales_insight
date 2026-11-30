# PCA - SALES INSIGHTS
# Without Scikit-Learn

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


# -------------------------------------------------
# 1. LOAD DATASET
# -------------------------------------------------

final_df = pd.read_csv("sales_insights_merged.csv")


# -------------------------------------------------
# 2. SELECT NUMERICAL FEATURES
# -------------------------------------------------

features = [
    "Customer_Age",
    "Unit_Price",
    "Quantity",
    "Discount_Percent",
    "Cost_Per_Unit",
    "Marketing_Spend",
    "Customer_Rating",
    "Delivery_Days",
    "Sales_Amount",
    "Profit"
]

X = final_df[features].values


# -------------------------------------------------
# 3. FUNCTION TO STANDARDIZE DATA
# -------------------------------------------------

def standardize_data(data):

    rows = len(data)
    columns = len(data[0])

    scaled_data = np.zeros((rows, columns))

    for j in range(columns):

        column = data[:, j]

        # Calculate mean manually
        mean = sum(column) / len(column)

        # Calculate standard deviation manually
        total = 0

        for value in column:
            total = total + (value - mean) ** 2

        std = (total / len(column)) ** 0.5

        # Standardize values
        for i in range(rows):

            if std != 0:
                scaled_data[i][j] = (
                    data[i][j] - mean
                ) / std

            else:
                scaled_data[i][j] = 0

    return scaled_data


X_scaled = standardize_data(X)


# -------------------------------------------------
# 4. CALCULATE COVARIANCE MATRIX
# -------------------------------------------------

covariance_matrix = np.cov(
    X_scaled,
    rowvar=False
)

print("\nCovariance Matrix:")
print(covariance_matrix)


# -------------------------------------------------
# 5. CALCULATE EIGENVALUES AND EIGENVECTORS
# -------------------------------------------------

eigenvalues, eigenvectors = np.linalg.eigh(
    covariance_matrix
)


# -------------------------------------------------
# 6. SORT EIGENVALUES FROM HIGHEST TO LOWEST
# -------------------------------------------------

sorted_index = np.argsort(eigenvalues)[::-1]

eigenvalues = eigenvalues[sorted_index]

eigenvectors = eigenvectors[:, sorted_index]


# -------------------------------------------------
# 7. SELECT FIRST TWO PRINCIPAL COMPONENTS
# -------------------------------------------------

PC1_vector = eigenvectors[:, 0]

PC2_vector = eigenvectors[:, 1]


# -------------------------------------------------
# 8. TRANSFORM DATA INTO PC1 AND PC2
# -------------------------------------------------

PC1 = np.dot(X_scaled, PC1_vector)

PC2 = np.dot(X_scaled, PC2_vector)


# Add PC1 and PC2 to dataset

final_df["PC1"] = PC1

final_df["PC2"] = PC2


# -------------------------------------------------
# 9. DISPLAY PCA VALUES
# -------------------------------------------------

print("\nPCA Values:")

print(
    final_df[
        ["PC1", "PC2"]
    ].head()
)


# -------------------------------------------------
# 10. EXPLAINED VARIANCE RATIO
# -------------------------------------------------

total_variance = sum(eigenvalues)

PC1_variance = eigenvalues[0] / total_variance

PC2_variance = eigenvalues[1] / total_variance


print("\nExplained Variance Ratio:")

print("PC1:", PC1_variance)

print("PC2:", PC2_variance)


print(
    "\nTotal Variance Explained:",
    PC1_variance + PC2_variance
)


# -------------------------------------------------
# 11. PCA SCATTER PLOT
# -------------------------------------------------

plt.figure(figsize=(8, 6))

plt.scatter(
    final_df["PC1"],
    final_df["PC2"]
)

plt.xlabel("Principal Component 1")

plt.ylabel("Principal Component 2")

plt.title("PCA of Sales Dataset")

plt.show()


print("\nPCA Completed Successfully!")