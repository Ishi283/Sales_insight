# SIMPLE LINEAR REGRESSION - SALES INSIGHTS
# Without Scikit-Learn

import pandas as pd
import matplotlib.pyplot as plt


# -------------------------------------------------
# 1. LOAD DATASET
# -------------------------------------------------

final_df = pd.read_csv("sales_insights_merged.csv")


# -------------------------------------------------
# 2. SELECT VARIABLES
# -------------------------------------------------

# X = Independent Variable
# Y = Dependent Variable

X = final_df["Marketing_Spend"]
Y = final_df["Sales_Amount"]


# Remove missing values

data = pd.DataFrame({
    "X": X,
    "Y": Y
})

data = data.dropna()

X = data["X"]
Y = data["Y"]

n = len(data)

print("Number of observations:", n)


# -------------------------------------------------
# 3. FUNCTION TO CALCULATE MEAN MANUALLY
# -------------------------------------------------

def calculate_mean(values):

    total = 0

    for value in values:
        total = total + value

    mean = total / len(values)

    return mean


X_mean = calculate_mean(X)
Y_mean = calculate_mean(Y)

print("\nMEANS")

print("Mean of Marketing Spend:", X_mean)
print("Mean of Sales Amount:", Y_mean)


# -------------------------------------------------
# 4. CALCULATE SLOPE
# -------------------------------------------------

def calculate_slope(X, Y, X_mean, Y_mean):

    numerator = 0
    denominator = 0

    for i in range(len(X)):

        x_difference = X.iloc[i] - X_mean
        y_difference = Y.iloc[i] - Y_mean

        numerator = numerator + (
            x_difference * y_difference
        )

        denominator = denominator + (
            x_difference ** 2
        )

    slope = numerator / denominator

    return slope


b1 = calculate_slope(
    X,
    Y,
    X_mean,
    Y_mean
)

print("\nSLOPE")

print("b1 =", b1)


# -------------------------------------------------
# 5. CALCULATE INTERCEPT
# -------------------------------------------------

def calculate_intercept(
    X_mean,
    Y_mean,
    slope
):

    intercept = Y_mean - (
        slope * X_mean
    )

    return intercept


b0 = calculate_intercept(
    X_mean,
    Y_mean,
    b1
)

print("\nINTERCEPT")

print("b0 =", b0)


# -------------------------------------------------
# 6. REGRESSION EQUATION
# -------------------------------------------------

print("\nREGRESSION EQUATION")

print(
    f"Sales Amount = {b0:.4f} "
    f"+ {b1:.4f} * Marketing Spend"
)


# -------------------------------------------------
# 7. CALCULATE PREDICTED VALUES
# -------------------------------------------------

predicted_values = []

for x in X:

    predicted_y = b0 + (b1 * x)

    predicted_values.append(predicted_y)


data["Predicted_Y"] = predicted_values


# -------------------------------------------------
# 8. CALCULATE RESIDUALS
# -------------------------------------------------

residuals = []

for i in range(n):

    error = (
        Y.iloc[i]
        - predicted_values[i]
    )

    residuals.append(error)


data["Residual"] = residuals


print("\nPREDICTIONS AND RESIDUALS")

print(
    data[
        [
            "X",
            "Y",
            "Predicted_Y",
            "Residual"
        ]
    ].head(10)
)


# -------------------------------------------------
# 9. CALCULATE SSE
# -------------------------------------------------

def calculate_SSE(Y, predicted):

    SSE = 0

    for i in range(len(Y)):

        error = (
            Y.iloc[i] - predicted[i]
        )

        SSE = SSE + (error ** 2)

    return SSE


SSE = calculate_SSE(
    Y,
    predicted_values
)

print("\nSSE =", SSE)


# -------------------------------------------------
# 10. CALCULATE SST
# -------------------------------------------------

def calculate_SST(Y, Y_mean):

    SST = 0

    for value in Y:

        difference = value - Y_mean

        SST = SST + (
            difference ** 2
        )

    return SST


SST = calculate_SST(
    Y,
    Y_mean
)

print("SST =", SST)


# -------------------------------------------------
# 11. CALCULATE R-SQUARED
# -------------------------------------------------

R2 = 1 - (SSE / SST)

print("\nR-SQUARED")

print("R-squared =", R2)

print(
    "R-squared Percentage =",
    R2 * 100,
    "%"
)


# -------------------------------------------------
# 12. PLOT REGRESSION
# -------------------------------------------------

plt.figure(figsize=(8, 6))


# Actual data points

plt.scatter(
    X,
    Y,
    label="Actual Data"
)


# Regression line

plt.plot(
    X,
    predicted_values,
    label="Regression Line"
)


plt.xlabel("Marketing Spend")

plt.ylabel("Sales Amount")

plt.title(
    "Marketing Spend vs Sales Amount"
)

plt.legend()

plt.grid()

plt.show()


print(
    "\nLinear Regression Completed Successfully!"
)