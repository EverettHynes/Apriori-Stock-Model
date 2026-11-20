import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ============================================================
# 1. SETTINGS
# ============================================================

# Find the database relative to this Python file
BASE_DIR = Path(__file__).resolve().parent
DATABASE_PATH = BASE_DIR / "data" / "trading.db"

# Stocks used to train the model
TRAINING_STOCKS = ["AAPL", "COP", "PSX"]

# Stocks the model has never seen during training
UNSEEN_STOCKS = ["SLB", "HAL"]

# Date ranges
TRAIN_START = "2025-01-01"
TRAIN_END = "2025-10-01"

VALIDATION_START = "2025-10-01"
VALIDATION_END = "2025-12-01"

TEST_START = "2025-12-01"
TEST_END = "2026-01-01"

# Features used by the model
FEATURES = [
    "price_vs_average_pct",
    "relative_volume",
    "return_5m_pct",
    "return_15m_pct",
    "recent_return_pct",
    "range_pct",
    "volatility_60m_pct"
]

TARGET = "future_return_pct"

# Folder for graphs
GRAPH_FOLDER = BASE_DIR / "results"
GRAPH_FOLDER.mkdir(exist_ok=True)


# ============================================================
# 2. LOAD DATABASE
# ============================================================

print("\nLOADING DATABASE")

if not DATABASE_PATH.exists():
    raise FileNotFoundError(
        f"Database not found: {DATABASE_PATH}"
    )

conn = sqlite3.connect(DATABASE_PATH)

df = pd.read_sql_query(
    "SELECT * FROM model_data",
    conn
)

conn.close()

if df.empty:
    raise ValueError("The database contains no records.")

print("Total records:", len(df))
print("Stocks:", sorted(df["symbol"].unique()))

# Convert timestamps
df["ts_utc"] = pd.to_datetime(df["ts_utc"], utc=True)
df["future_time"] = pd.to_datetime(df["future_time"], utc=True)

# Sort by stock and time
df = df.sort_values(["symbol", "ts_utc"]).copy()


# ============================================================
# 3. FEATURE ENGINEERING
# ============================================================

print("\nCREATING ADDITIONAL FEATURES")

# Calculate percentage return over the previous 5 minutes
df["return_5m_pct"] = (
    df.groupby("symbol")["current_close"]
    .pct_change(1) * 100
)

# Calculate percentage return over the previous 15 minutes
df["return_15m_pct"] = (
    df.groupby("symbol")["current_close"]
    .pct_change(3) * 100
)

# Calculate the average price over the previous 60 minutes
df["average_price_60m"] = (
    df.groupby("symbol")["current_close"]
    .transform(
        lambda x: x.rolling(12, min_periods=6).mean()
    )
)

# Compare current price to its recent average
df["price_vs_average_pct"] = (
    (df["current_close"] - df["average_price_60m"])
    / df["average_price_60m"] * 100
)

# Calculate average volume over the previous 60 minutes
df["average_volume_60m"] = (
    df.groupby("symbol")["volume"]
    .transform(
        lambda x: x.rolling(12, min_periods=6).mean()
    )
)

# Compare current volume to its recent average
df["relative_volume"] = (
    df["volume"] / df["average_volume_60m"]
)

# Calculate volatility using the standard deviation
# of the previous 12 five-minute returns
df["volatility_60m_pct"] = (
    df.groupby("symbol")["return_5m_pct"]
    .transform(
        lambda x: x.rolling(12, min_periods=6).std()
    )
)

# Remove rows with missing or infinite values
df = df.replace([np.inf, -np.inf], np.nan)

df = df.dropna(
    subset=FEATURES + [TARGET]
).copy()

print("Records after feature creation:", len(df))


# ============================================================
# 4. SEPARATE TRAINING, VALIDATION, AND TEST DATA
# ============================================================

print("\nPREPARING DATA SPLITS")

# Only use the three training stocks
training_data = df[
    df["symbol"].isin(TRAINING_STOCKS)
].copy()

# Training: January through September
train_df = training_data[
    (training_data["ts_utc"] >= TRAIN_START) &
    (training_data["future_time"] < TRAIN_END)
].copy()

# Validation: October and November
validation_df = training_data[
    (training_data["ts_utc"] >= VALIDATION_START) &
    (training_data["future_time"] < VALIDATION_END)
].copy()

# Testing: December
test_df = training_data[
    (training_data["ts_utc"] >= TEST_START) &
    (training_data["future_time"] < TEST_END)
].copy()

print("Training records:", len(train_df))
print("Validation records:", len(validation_df))
print("Testing records:", len(test_df))

if train_df.empty or test_df.empty:
    raise ValueError(
        "Training or testing data is empty. Check your database dates."
    )

# Separate features and target
X_train = train_df[FEATURES]
y_train = train_df[TARGET]

X_validation = validation_df[FEATURES]
y_validation = validation_df[TARGET]

X_test = test_df[FEATURES]
y_test = test_df[TARGET]


# ============================================================
# 5. STANDARDIZE FEATURES
# ============================================================

print("\nSTANDARDIZING FEATURES")

scaler = StandardScaler()

# Fit the scaler ONLY on training data
X_train_scaled = scaler.fit_transform(X_train)

# Apply the same scaling to other datasets
X_validation_scaled = scaler.transform(X_validation)
X_test_scaled = scaler.transform(X_test)


# ============================================================
# 6. TRAIN LINEAR REGRESSION MODEL
# ============================================================

print("\nTRAINING MODEL")

model = LinearRegression()

model.fit(
    X_train_scaled,
    y_train
)

print("MODEL TRAINING COMPLETE")


# ============================================================
# 7. EVALUATION FUNCTION
# ============================================================

def evaluate_model(name, actual, predictions):

    mae = mean_absolute_error(actual, predictions)

    rmse = np.sqrt(
        mean_squared_error(actual, predictions)
    )

    r2 = r2_score(actual, predictions)

    print(f"\n{name}")
    print("-" * 35)
    print(f"MAE:  {mae:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"R2:   {r2:.4f}")

    return mae, rmse, r2


# ============================================================
# 8. VALIDATION AND NORMAL TESTING
# ============================================================

validation_predictions = model.predict(
    X_validation_scaled
)

test_predictions = model.predict(
    X_test_scaled
)

print("\nMODEL RESULTS")

evaluate_model(
    "VALIDATION RESULTS",
    y_validation,
    validation_predictions
)

evaluate_model(
    "TEST RESULTS - TRAINING STOCKS",
    y_test,
    test_predictions
)


# ============================================================
# 9. BASELINE COMPARISON
# ============================================================

print("\nBASELINE COMPARISON")

# Baseline 1: Always predict zero return
zero_predictions = np.zeros(len(y_test))

# Baseline 2: Always predict the average training return
mean_predictions = np.full(
    len(y_test),
    y_train.mean()
)

evaluate_model(
    "LINEAR REGRESSION",
    y_test,
    test_predictions
)

evaluate_model(
    "ZERO RETURN BASELINE",
    y_test,
    zero_predictions
)

evaluate_model(
    "TRAINING AVERAGE BASELINE",
    y_test,
    mean_predictions
)


# ============================================================
# 10. TEST ON DIFFERENT STOCKS
# ============================================================

print("\nTESTING ON STOCKS NEVER USED IN TRAINING")

# Select only SLB and HAL during December
unseen_df = df[
    (df["symbol"].isin(UNSEEN_STOCKS)) &
    (df["ts_utc"] >= TEST_START) &
    (df["future_time"] < TEST_END)
].copy()

if unseen_df.empty:

    print("No unseen-stock testing records found.")

else:

    X_unseen = unseen_df[FEATURES]
    y_unseen = unseen_df[TARGET]

    # Use the original scaler and model
    X_unseen_scaled = scaler.transform(X_unseen)

    unseen_predictions = model.predict(
        X_unseen_scaled
    )

    evaluate_model(
        "UNSEEN STOCK RESULTS",
        y_unseen,
        unseen_predictions
    )

    # Evaluate each stock separately
    print("\nRESULTS FOR EACH UNSEEN STOCK")

    for stock in UNSEEN_STOCKS:

        stock_df = unseen_df[
            unseen_df["symbol"] == stock
        ]

        if stock_df.empty:
            print(f"\n{stock}: No testing data available.")
            continue

        stock_X = scaler.transform(
            stock_df[FEATURES]
        )

        stock_predictions = model.predict(stock_X)

        evaluate_model(
            stock,
            stock_df[TARGET],
            stock_predictions
        )

    # Compare unseen predictions to the same baselines
    unseen_zero = np.zeros(len(y_unseen))

    unseen_mean = np.full(
        len(y_unseen),
        y_train.mean()
    )

    print("\nUNSEEN STOCK BASELINE COMPARISON")

    evaluate_model(
        "UNSEEN STOCK LINEAR REGRESSION",
        y_unseen,
        unseen_predictions
    )

    evaluate_model(
        "UNSEEN STOCK ZERO BASELINE",
        y_unseen,
        unseen_zero
    )

    evaluate_model(
        "UNSEEN STOCK TRAINING MEAN BASELINE",
        y_unseen,
        unseen_mean
    )


# ============================================================
# 11. MODEL COEFFICIENTS
# ============================================================

print("\nMODEL COEFFICIENTS")

for feature, coefficient in zip(FEATURES, model.coef_):

    print(f"{feature}: {coefficient:.6f}")

print("Intercept:", model.intercept_)


# ============================================================
# 12. SAMPLE PREDICTIONS
# ============================================================

results = test_df[
    ["symbol", "ts_utc", TARGET]
].copy()

results["Predicted Return"] = test_predictions

results["Error"] = (
    results[TARGET] - results["Predicted Return"]
)

results = results.rename(
    columns={
        "ts_utc": "Date",
        TARGET: "Actual Return"
    }
)

print("\nSAMPLE PREDICTIONS")

print(
    results.head(15).to_string(index=False)
)


# ============================================================
# 13. GRAPH 1: ACTUAL VS PREDICTED RETURNS
# ============================================================

plt.figure(figsize=(9, 6))

plt.scatter(
    y_test,
    test_predictions,
    alpha=0.35
)

# Perfect predictions would fall on this line
minimum = min(y_test.min(), test_predictions.min())
maximum = max(y_test.max(), test_predictions.max())

plt.plot(
    [minimum, maximum],
    [minimum, maximum],
    linestyle="--"
)

plt.xlabel("Actual Future Return (%)")
plt.ylabel("Predicted Future Return (%)")
plt.title("Actual vs Predicted Returns - Test Data")
plt.grid(True)

plt.tight_layout()

plt.savefig(
    GRAPH_FOLDER / "actual_vs_predicted.png"
)

plt.show()
plt.close()


# ============================================================
# 14. GRAPH 2: PREDICTION ERRORS
# ============================================================

errors = y_test - test_predictions

plt.figure(figsize=(9, 6))

plt.hist(
    errors,
    bins=40,
    edgecolor="black"
)

plt.xlabel("Prediction Error (percentage points)")
plt.ylabel("Number of Predictions")
plt.title("Distribution of Prediction Errors")
plt.grid(True)

plt.tight_layout()

plt.savefig(
    GRAPH_FOLDER / "prediction_errors.png"
)

plt.show()
plt.close()


# ============================================================
# 15. GRAPH 3: FEATURE IMPORTANCE / COEFFICIENTS
# ============================================================

plt.figure(figsize=(10, 6))

plt.bar(
    FEATURES,
    model.coef_
)

plt.axhline(0, linestyle="--")

plt.xlabel("Features")
plt.ylabel("Coefficient")
plt.title("Linear Regression Coefficients")

plt.xticks(rotation=35, ha="right")
plt.grid(axis="y")

plt.tight_layout()

plt.savefig(
    GRAPH_FOLDER / "feature_coefficients.png"
)

plt.show()
plt.close()


# ============================================================
# 16. GRAPH 4: UNSEEN STOCK PREDICTIONS
# ============================================================

if not unseen_df.empty:

    plt.figure(figsize=(9, 6))

    plt.scatter(
        y_unseen,
        unseen_predictions,
        alpha=0.35
    )

    minimum = min(
        y_unseen.min(),
        unseen_predictions.min()
    )

    maximum = max(
        y_unseen.max(),
        unseen_predictions.max()
    )

    plt.plot(
        [minimum, maximum],
        [minimum, maximum],
        linestyle="--"
    )

    plt.xlabel("Actual Future Return (%)")
    plt.ylabel("Predicted Future Return (%)")
    plt.title("Predictions on Unseen Stocks")

    plt.grid(True)
    plt.tight_layout()

    plt.savefig(
        GRAPH_FOLDER / "unseen_stock_predictions.png"
    )

    plt.show()
    plt.close()


print("\nALL GRAPHS SAVED IN:")
print(GRAPH_FOLDER)

print("\nMODEL ANALYSIS COMPLETE")