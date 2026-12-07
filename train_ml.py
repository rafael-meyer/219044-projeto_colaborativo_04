import os
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn import svm
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import RepeatedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

path_df = os.path.join(Path.cwd(), "data", "processed", "data_clean_no_outliers.csv")
df = pd.read_csv(path_df)

# Colunas a remover
drop_cols = (
    [
        "id",
        "collection_dt",
        "birth_date",
        "state",
        "srq_score",
        "target_cmd",
        "suicidal_ideation",
        "ucla_score",
        "collection_period",
        "region_group"
    ]
    + [f"srq_{i:02d}" for i in range(1, 21)]
    + [f"ucla_{i:02d}" for i in range(1, 21)]
)

X = df.drop(columns=drop_cols)
y = df["srq_score"]

num_columns = [
    "age",
    "study_work_h_week",
    "social_min_day",
    "max_offline_min",
    "stream_days_week",
    "stream_h_day",
    "episodes_in_row",
]
cat_columns = ["sex"]

# Pré-processamento
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), num_columns),
        ("cat", OneHotEncoder(drop="first"), cat_columns),
    ],
    remainder="passthrough",
)

models = {
    "Ridge (alpha=1.0)": Ridge(alpha=1.0),
    "RidgeCV (regularizado)": RidgeCV(alphas=np.logspace(-1, 3, 50)),
    "Random Forest": RandomForestRegressor(
        n_estimators=300, max_depth=5, min_samples_leaf=5, random_state=42
    ),
    "SVR": svm.SVR(C=2.0),
}

# Split único
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("=== SPLIT ÚNICO (test_size=0.2, random_state=42) ===")
for name, model in models.items():
    pipe = Pipeline([("prep", preprocessor), ("model", model)])
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)
    print(
        f"{name:24s} -> MAE: {mean_absolute_error(y_test, y_pred):.2f} | "
        f"RMSE: {root_mean_squared_error(y_test, y_pred):.2f} | "
        f"R2: {r2_score(y_test, y_pred):.2f}"
    )

# Validação Cruzada Repetida
cv = RepeatedKFold(n_splits=5, n_repeats=10, random_state=42)
print("\n=== VALIDAÇÃO CRUZADA (5-Fold x 10 repetições) ===")
for name, model in models.items():
    pipe = Pipeline([("prep", preprocessor), ("model", model)])
    scores = cross_validate(
        pipe,
        X,
        y,
        cv=cv,
        scoring=(
            "neg_mean_absolute_error",
            "neg_root_mean_squared_error",
            "r2",
        ),
    )
    print(
        f"{name:24s} -> MAE: {-scores['test_neg_mean_absolute_error'].mean():.2f} "
        f"(±{-scores['test_neg_mean_absolute_error'].std():.2f}) | "
        f"RMSE: {-scores['test_neg_root_mean_squared_error'].mean():.2f} | "
        f"R2: {scores['test_r2'].mean():.2f}"
    )