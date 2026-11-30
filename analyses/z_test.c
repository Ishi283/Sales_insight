# TWO-SAMPLE Z-TEST
# Business Customers vs Retail Customers
# Without Statsmodels

import pandas as pd
import math


# -------------------------------------------------
# 1. LOAD DATASET
# -------------------------------------------------

df = pd.read_csv(
    "sales_insights_merged(1).csv"
)


# -------------------------------------------------
# 2. CREATE TWO GROUPS
# -------------------------------------------------

business_sales = df[
    df["Customer_Type"] == "Business"
]["Sales_Amount"].dropna()


retail_sales = df[
    df["Customer_Type"] == "Retail"
]["Sales_Amount"].dropna()


# -------------------------------------------------
# 3. FUNCTION TO CALCULATE MEAN
# -------------------------------------------------

def calculate_mean(data):

    total = 0

    for value in data:
        total = total + value

    mean = total / len(data)

    return mean


# -------------------------------------------------
# 4. FUNCTION TO CALCULATE VARIANCE
# -------------------------------------------------

def calculate_variance(data, mean):

    total = 0

    for value in data:

        difference = value - mean

        total = total + difference ** 2

    # Sample variance
    variance = total / (len(data) - 1)

    return variance


# -------------------------------------------------
# 5. CALCULATE BASIC VALUES
# -------------------------------------------------

n1 = len(business_sales)
n2 = len(retail_sales)

mean1 = calculate_mean(business_sales)
mean2 = calculate_mean(retail_sales)

variance1 = calculate_variance(
    business_sales,
    mean1
)

variance2 = calculate_variance(
    retail_sales,
    mean2
)


print("Business Customers:")

print("Sample Size:", n1)
print("Mean Sales:", mean1)
print("Variance:", variance1)


print("\nRetail Customers:")

print("Sample Size:", n2)
print("Mean Sales:", mean2)
print("Variance:", variance2)


# -------------------------------------------------
# 6. CALCULATE STANDARD ERROR
# -------------------------------------------------

standard_error = math.sqrt(
    (variance1 / n1)
    +
    (variance2 / n2)
)

print(
    "\nStandard Error:",
    standard_error
)


# -------------------------------------------------
# 7. CALCULATE Z-STATISTIC
# -------------------------------------------------

z_stat = (
    mean1 - mean2
) / standard_error


print(
    "\nZ-Statistic:",
    z_stat
)


# -------------------------------------------------
# 8. CALCULATE P-VALUE
# -------------------------------------------------

# Normal CDF using error function

def normal_cdf(z):

    return (
        1 + math.erf(
            z / math.sqrt(2)
        )
    ) / 2


# Two-tailed p-value

p_value = 2 * (
    1 - normal_cdf(abs(z_stat))
)


print(
    "P-Value:",
    p_value
)


# -------------------------------------------------
# 9. SIGNIFICANCE LEVEL
# -------------------------------------------------

alpha = 0.05


# -------------------------------------------------
# 10. DECISION
# -------------------------------------------------

print(
    "\n----- Z-Test Results -----"
)

print("Z-Statistic:", z_stat)

print("P-Value:", p_value)

print("Alpha:", alpha)


if p_value < alpha:

    print(
        "\nReject the Null Hypothesis (H0)"
    )

    print(
        "There is a statistically significant "
        "difference between the mean sales of "
        "Business and Retail customers."
    )

else:

    print(
        "\nFail to Reject the Null Hypothesis (H0)"
    )

    print(
        "There is no statistically significant "
        "difference between the mean sales of "
        "Business and Retail customers."
    )