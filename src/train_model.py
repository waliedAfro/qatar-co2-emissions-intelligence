from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression, LogisticRegression

import pandas as pd
import numpy as np 
import matplotlib.pyplot as plt
import seaborn as sns

import warnings

from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, mean_absolute_error, mean_squared_error, r2_score, silhouette_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
warnings.filterwarnings("ignore")
sns.set_style("whitegrid")
RANDOM_STATE = 42

#===================================================================
# 1. Load Data
#===================================================================

df = pd.read_csv('data/qatar_companies_co2_realistic.csv')
print("\n=========== Shape : ===================\n" , df.shape)
print("\n==============Missing Value ==========\n" , df.isnull().sum())
print("\n============== Data Type ==============\n" , df.dtypes)

#====================================================================
# 2. Exploratory Data Analysis
#====================================================================

print('\n==================== Descriptive Statistics ==================\n')
print(df.describe().T)

# distrubition of Target 

fig, axes = plt.subplots(1, 3, figsize=(18, 6))
sns.histplot(df["co2_emissions_kg"], kde=True, ax=axes[0], color="steelblue")
axes[0].set_title("Distribution of CO2 Emissions")

sns.boxplot(x="sector", y="co2_emissions_kg", data=df, ax=axes[1])
axes[1].set_title("CO2 Emissions by Sector")
axes[1].tick_params(axis="x", rotation=45)

sns.boxplot(x="generator_type", y="co2_emissions_kg", data=df, ax=axes[2])
axes[2].set_title("CO2 Emissions by Generator Type")

#plt.tight_layout()
#plt.savefig("eda_overview.png", dpi=120)
#plt.show()

# Correlation heatmap (numeric only)
plt.figure(figsize=(14, 8))
numeric_df = df.select_dtypes(include=np.number)
sns.heatmap(numeric_df.corr(), annot=True, fmt=".2f", cmap="coolwarm")
plt.title("Correlation Matrix")
plt.tight_layout()
#plt.savefig("correlation_matrix.png", dpi=120)
#plt.show()

#===================================================================
#3. Feature Engineering 
#====================================================================
df_fe = df.copy()

# Derived features

df_fe["energy_per_m2"]     = df_fe["electricity_consumption_kwh"] / df_fe["area_m2"]
df_fe["energy_per_emp"]    = df_fe["electricity_consumption_kwh"] / df_fe["employees"].replace(0, np.nan)
df_fe["computers_per_emp"] = df_fe["num_computers"] / df_fe["employees"].replace(0, np.nan)
df_fe["servers_per_emp"]   = df_fe["num_servers"] / df_fe["employees"].replace(0, np.nan)
df_fe["has_generator"]     = (df_fe["generator_type"] != "none").astype(int)
df_fe["fuel_per_m2"]       = df_fe["generator_fuel_liters"] / df_fe["area_m2"]

# Drop ID and target from features
FEATURES = [c for c in df_fe.columns
            if c not in ["company_id", "co2_emissions_kg"]]
TARGET_REG = "co2_emissions_kg"
TARGET_CLF = "generator_type"

NUM_FEATURES = df_fe[FEATURES].select_dtypes(include=np.number).columns.tolist()
CAT_FEATURES = df_fe[FEATURES].select_dtypes(include="object").columns.tolist()
# Remove target from categorical list if present
CAT_FEATURES = [c for c in CAT_FEATURES if c != TARGET_CLF]
print('\n===================== Feature Engineering ========================\n')
print("\nNumeric features:", NUM_FEATURES)
print("Categorical features:", CAT_FEATURES)

print(df_fe.head())
#=================================================================================
# 4.PREPROCESSING PIPELINE
#=================================================================================

numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_transformer, NUM_FEATURES),
    ("cat", categorical_transformer, CAT_FEATURES)
])

# =============================================================
# 5. REGRESSION — PREDICT CO2 EMISSIONS
# =============================================================

X = df_fe[FEATURES]
y = df_fe[TARGET_REG]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE
)

reg_models = {
    "Linear Regression":  LinearRegression(),
    "Ridge":              Ridge(alpha=1.0, random_state=RANDOM_STATE),
    "Random Forest":      RandomForestRegressor(n_estimators=300, random_state=RANDOM_STATE),
    "Gradient Boosting":  GradientBoostingRegressor(n_estimators=300, random_state=RANDOM_STATE),
}

reg_results = {}

for name, model in reg_models.items():
    pipe = Pipeline(steps=[("prep", preprocessor), 
                           ("model", model)])
    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_test)

    mae  = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    r2   = r2_score(y_test, preds)

    reg_results[name] = {"MAE": mae, "RMSE": rmse, "R2": r2, "pipeline": pipe}
    print(f"\n[Regression] {name}")
    print(f"  MAE  = {mae:,.2f}")
    print(f"  RMSE = {rmse:,.2f}")
    print(f"  R²   = {r2:.4f}")

# Best regression model
best_reg_name = max(reg_results, key=lambda k: reg_results[k]["R2"])
best_reg = reg_results[best_reg_name]["pipeline"]
print(f"\n>>> Best regression model: {best_reg_name}")

# Actual vs Predicted plot
plt.figure(figsize=(7, 6))
preds = best_reg.predict(X_test)
plt.scatter(y_test, preds, alpha=0.6, edgecolor="k")
lims = [min(y_test.min(), preds.min()), max(y_test.max(), preds.max())]
plt.plot(lims, lims, "r--", label="Perfect prediction")
plt.xlabel("Actual CO2 (kg)")
plt.ylabel("Predicted CO2 (kg)")
plt.title(f"Actual vs Predicted — {best_reg_name}")
plt.legend()
plt.tight_layout()
plt.savefig("regression_actual_vs_pred.png", dpi=120)
plt.show()

# Feature importance (if tree-based)
if hasattr(best_reg.named_steps["model"], "feature_importances_"):
    ohe = best_reg.named_steps["prep"].named_transformers_["cat"]\
              .named_steps["onehot"]
    cat_names = ohe.get_feature_names_out(CAT_FEATURES)
    feat_names = NUM_FEATURES + list(cat_names)
    importances = best_reg.named_steps["model"].feature_importances_
    imp_df = pd.DataFrame({"feature": feat_names, "importance": importances})\
               .sort_values("importance", ascending=False).head(20)

    plt.figure(figsize=(9, 7))
    sns.barplot(x="importance", y="feature", data=imp_df, palette="viridis")
    plt.title(f"Top 20 Feature Importances — {best_reg_name}")
    plt.tight_layout()
    plt.savefig("feature_importance.png", dpi=120)
    plt.show()

    print("\nTop features:\n", imp_df)


# =============================================================
# 6. CLASSIFICATION — PREDICT GENERATOR TYPE
# =============================================================
X_clf = df_fe.drop(columns=[TARGET_CLF, TARGET_REG, "company_id"])
y_clf = df_fe[TARGET_CLF]

# Refresh feature lists for classification
NUM_FEATURES_C = X_clf.select_dtypes(include=np.number).columns.tolist()
CAT_FEATURES_C = X_clf.select_dtypes(include="object").columns.tolist()

preprocessor_clf = ColumnTransformer(transformers=[
    ("num", numeric_transformer, NUM_FEATURES_C),
    ("cat", categorical_transformer, CAT_FEATURES_C)
])

Xc_train, Xc_test, yc_train, yc_test = train_test_split(
    X_clf, y_clf, test_size=0.2, random_state=RANDOM_STATE, stratify=y_clf
)

clf_models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
    "Random Forest":       RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE),
    "Gradient Boosting":   GradientBoostingClassifier(n_estimators=300, random_state=RANDOM_STATE),
}

clf_results = {}
for name, model in clf_models.items():
    pipe = Pipeline(steps=[("prep", preprocessor_clf), ("model", model)])
    pipe.fit(Xc_train, yc_train)
    preds = pipe.predict(Xc_test)
    acc = accuracy_score(yc_test, preds)
    clf_results[name] = {"accuracy": acc, "pipeline": pipe, "preds": preds}
    print(f"\n[Classification] {name} — Accuracy = {acc:.4f}")
    print(classification_report(yc_test, preds))

best_clf_name = max(clf_results, key=lambda k: clf_results[k]["accuracy"])
best_clf = clf_results[best_clf_name]["pipeline"]
print(f"\n>>> Best classifier: {best_clf_name}")

# Confusion matrix
cm = confusion_matrix(yc_test, clf_results[best_clf_name]["preds"],
                      labels=best_clf.classes_)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=best_clf.classes_, yticklabels=best_clf.classes_)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title(f"Confusion Matrix — {best_clf_name}")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=120)
plt.show()

# =============================================================
# 7. CLUSTERING — SEGMENT COMPANIES
# =============================================================
cluster_features = [
    "area_m2", "employees", "num_computers", "num_servers",
    "electricity_consumption_kwh", "generator_fuel_liters",
    "co2_emissions_kg"
]
X_clu = df[cluster_features].copy()

scaler = StandardScaler()
X_clu_scaled = scaler.fit_transform(X_clu)

# Elbow method
inertias = []
K_range = range(2, 11)
for k in K_range:
    km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
    km.fit(X_clu_scaled)
    inertias.append(km.inertia_)

plt.figure(figsize=(8, 5))
plt.plot(K_range, inertias, marker="o")
plt.xlabel("Number of clusters (k)")
plt.ylabel("Inertia")
plt.title("Elbow Method for Optimal k")
plt.tight_layout()
plt.savefig("elbow.png", dpi=120)
plt.show()

# Fit k-means with chosen k (e.g., 4)
K = 4
km = KMeans(n_clusters=K, random_state=RANDOM_STATE, n_init=10)
df["cluster"] = km.fit_predict(X_clu_scaled)

print(f"\nSilhouette score (k={K}): {silhouette_score(X_clu_scaled, df['cluster']):.4f}")
print("\nCluster profile (mean values):")
print(df.groupby("cluster")[cluster_features].mean().round(1))

# PCA visualization
pca = PCA(n_components=2, random_state=RANDOM_STATE)
X_pca = pca.fit_transform(X_clu_scaled)
plt.figure(figsize=(8, 6))
sns.scatterplot(x=X_pca[:, 0], y=X_pca[:, 1],
                hue=df["cluster"], palette="tab10", s=60)
plt.title(f"K-Means Clusters (k={K}) — PCA projection")
plt.xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.1%})")
plt.ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.1%})")
plt.tight_layout()
plt.savefig("clusters_pca.png", dpi=120)
plt.show()

# =============================================================
# 8. HYPERPARAMETER TUNING (Optional example)
# =============================================================
print("\n--- GridSearchCV for Random Forest Regressor ---")
param_grid = {
    "model__n_estimators":      [200, 400],
    "model__max_depth":         [None, 10, 20],
    "model__min_samples_split": [2, 5],
}
gs = GridSearchCV(
    Pipeline(steps=[("prep", preprocessor),
                    ("model", RandomForestRegressor(random_state=RANDOM_STATE))]),
    param_grid, cv=5, scoring="r2", n_jobs=-1
)
gs.fit(X_train, y_train)
print("Best params:", gs.best_params_)
print("Best CV R² :", round(gs.best_score_, 4))
print("Test R²    :", round(gs.score(X_test, y_test), 4))

# Save best model
import joblib
joblib.dump(gs.best_estimator_, "best_co2_regressor.pkl")
print("\nBest regressor saved to best_co2_regressor.pkl")


