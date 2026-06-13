import warnings
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

warnings.filterwarnings("ignore")
np.random.seed(42)

# --- Data Loading ---
try:
    df = pd.read_csv("train.csv")
    print(f"Dataset successfully loaded. Shape: {df.shape}")
except FileNotFoundError:
    print(
        "Error: 'train.csv' not found. Please check your current working directory."
    )
    exit()

# --- Data Cleaning & Preprocessing ---
# Drop rows where target variable 'Price' is missing
df = df.dropna(subset=["Price"])

# Handling the 33-bedroom outlier discovered during basic statistics
df = df[df["number of bedrooms"] < 20]

# Remove identifier and date columns that act as categorical noise
columns_to_drop = ["id", "Date", "Postal Code"]
df = df.drop(columns=[col for col in columns_to_drop if col in df.columns])

# Fill missing values in numeric features with the mean
numeric_columns = df.select_dtypes(include=[np.number]).columns.tolist()
if "Price" in numeric_columns:
    numeric_columns.remove("Price")

df_numeric = df[numeric_columns + ["Price"]].copy()
df_numeric = df_numeric.fillna(df_numeric.mean())

# Split features and target
X = df_numeric.drop("Price", axis=1)
y = df_numeric["Price"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"Training features shape: {X_train.shape}")
print(f"Testing features shape: {X_test.shape}")

# Scale features for linear models
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# --- Model Training & Evaluation ---
models = {
    "Linear Regression": LinearRegression(),
    "Ridge Regression": Ridge(alpha=100.0),
    "Decision Tree": DecisionTreeRegressor(max_depth=10, random_state=42),
    "Random Forest": RandomForestRegressor(
        n_estimators=100, max_depth=15, random_state=42
    ),
    "Gradient Boosting": GradientBoostingRegressor(
        n_estimators=100, learning_rate=0.1, random_state=42
    ),
}

results = {}

for name, model in models.items():
   
    if name in ["Linear Regression", "Ridge Regression"]:
        model.fit(X_train_scaled, y_train)
        predictions = model.predict(X_test_scaled)
    else:
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)

    results[name] = {
        "RMSE": np.sqrt(mean_squared_error(y_test, predictions)),
        "MAE": mean_absolute_error(y_test, predictions),
        "R2": r2_score(y_test, predictions),
        "Predictions": predictions,
    }

comparison_df = pd.DataFrame(
    {
        "Model": list(results.keys()),
        "RMSE": [results[m]["RMSE"] for m in results.keys()],
        "MAE": [results[m]["MAE"] for m in results.keys()],
        "R2 Score": [results[m]["R2"] for m in results.keys()],
    }
).sort_values("R2 Score", ascending=False)

print("\nModel Performance Comparison:")
print(comparison_df.to_string(index=False))

best_model_name = comparison_df.iloc[0]["Model"]
best_r2 = comparison_df.iloc[0]["R2 Score"]
best_predictions = results[best_model_name]["Predictions"]

# --- Cross-Validation ---
print("\nRunning Cross-Validation...")
for name, model in models.items():
    if name in ["Linear Regression", "Ridge Regression"]:
        cv_scores = cross_val_score(
            model, X_train_scaled, y_train, cv=5, scoring="r2", n_jobs=-1
        )
    else:
        cv_scores = cross_val_score(
            model, X_train, y_train, cv=5, scoring="r2", n_jobs=-1
        )
    print(f"  {name} CV R²: {cv_scores.mean():.4f} (± {cv_scores.std():.4f})")

# --- Feature Importance (Using Random Forest) ---
feature_importance = pd.DataFrame(
    {"Feature": X.columns, "Importance": models["Random Forest"].feature_importances_}
).sort_values("Importance", ascending=False)

print("\nTop 10 Most Influential Features:")
print(feature_importance.head(10).to_string(index=False))

# --- Error Metrics Setup ---
residuals = y_test.values - best_predictions
mae_error = np.mean(np.abs(residuals))
rmse_error = np.sqrt(np.mean(residuals**2))
median_error = np.median(np.abs(residuals))

# --- Visualizations ---
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle(
    "House Price Prediction Model Analysis", fontsize=16, fontweight="bold"
)

r2_scores = comparison_df["R2 Score"].values
colors = [
    "forestgreen" if score == best_r2 else "slategrey" for score in r2_scores
]
axes[0, 0].barh(comparison_df["Model"].values, r2_scores, color=colors)
axes[0, 0].set_xlabel("R² Score")
axes[0, 0].set_title("Model Comparison (R²)")
axes[0, 0].set_xlim([0, 1])
for i, v in enumerate(r2_scores):
    axes[0, 0].text(v + 0.02, i, f"{v:.4f}", va="center")

axes[0, 1].scatter(y_test, best_predictions, alpha=0.4, color="teal")
axes[0, 1].plot(
    [y_test.min(), y_test.max()], [y_test.min(), y_test.max()], "r--", lw=2
)
axes[0, 1].set_xlabel("Actual Price")
axes[0, 1].set_ylabel("Predicted Price")
axes[0, 1].set_title(f"{best_model_name}: Actual vs Predicted")
axes[0, 1].grid(alpha=0.3)

top_features = feature_importance.head(8)
axes[1, 0].barh(
    top_features["Feature"], top_features["Importance"], color="darkorange"
)
axes[1, 0].set_xlabel("Importance Weight")
axes[1, 0].set_title("Top 8 Predictor Variables")
axes[1, 0].invert_yaxis()


axes[1, 1].hist(residuals, bins=30, color="crimson", alpha=0.6, edgecolor="black")
axes[1, 1].axvline(x=0, color="black", linestyle="--", linewidth=1.5)
axes[1, 1].set_xlabel("Residual Error Value")
axes[1, 1].set_ylabel("Frequency")
axes[1, 1].set_title("Distribution of Errors")
axes[1, 1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig("model_evaluation.png", dpi=300, bbox_inches="tight")
print("\nEvaluation graphs successfully saved to 'model_evaluation.png'.")

print(
    f"""
================================================================================
                                 EXECUTIVE SUMMARY
================================================================================
We evaluated 5 regression variants across {df_numeric.shape[0]} valid real estate data points. 

The baseline processing used {len(numeric_columns)} feature constraints after filtering identity 
and location-tag noise. Out of all tested variations, the {best_model_name} architecture 
delivered the best predictive performance, showing an R² score of {best_r2:.4f}.

Key Metrics Summary ({best_model_name}):
- Average Expected Deviation (MAE): ${mae_error:,.2f}
- Root Squared Error Standard (RMSE): ${rmse_error:,.2f}
- True Median Prediction Error: ${median_error:,.2f}

Core Drivers:
The top 3 structural factors impacting property valuation assessments are: 
{', '.join(feature_importance.head(3)['Feature'].values)}.
================================================================================
"""
)