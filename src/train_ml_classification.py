import os
from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    RandomizedSearchCV,
    RepeatedStratifiedKFold,
    StratifiedKFold,
    cross_validate,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# 1. Carregamento dos dados
path_df = os.path.join(Path.cwd(), "data", "processed", "data_clean2_no_nan.csv")
df = pd.read_csv(path_df)

core_cols = [
    "sex", "age", "studies", "works", "physical_activity", "has_partner",
    "social_min_day", "uses_twitter", "uses_instagram", "uses_dating_apps",
    "compares_others", "dissatisfied_self", "appearance_concern", "anxious_offline",
    "stream_h_day", "parasocial_bond", "sad_series_end",
]

X = df[core_cols]
y = df["target_cmd"]

# 2. Pré-processamento com saída densa (sparse_threshold=0) para suportar HistGradientBoosting
prep = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), ["age", "social_min_day", "stream_h_day"]),
        ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), ["sex"]),
    ],
    remainder="passthrough",
    sparse_threshold=0,
)

# 3. Definição dos modelos base e grades de hiperparâmetros
search_spaces = {
    "LogisticRegression": {
        "estimator": LogisticRegression(
            solver="saga", max_iter=3000, random_state=42
        ),
        "param_distributions": {
            "clf__C": np.logspace(-3, 2, 15),
            "clf__l1_ratio": [0.0, 0.25, 0.5, 0.75, 1.0],
            "clf__class_weight": [None, "balanced"],
        },
    },
    "RandomForestClassifier": {
        "estimator": RandomForestClassifier(random_state=42, n_jobs=1),
        "param_distributions": {
            "clf__n_estimators": [200, 400],
            "clf__max_depth": [3, 4, 6, None],
            "clf__min_samples_leaf": [4, 8, 15],
            "clf__max_features": ["sqrt", 0.5],
            "clf__class_weight": [None, "balanced"],
        },
    },
    "HistGradientBoosting": {
        "estimator": HistGradientBoostingClassifier(
            early_stopping=True,
            validation_fraction=0.15,
            n_iter_no_change=15,
            random_state=42,
        ),
        "param_distributions": {
            "clf__learning_rate": [0.02, 0.05, 0.1],
            "clf__max_iter": [100, 250],
            "clf__max_leaf_nodes": [7, 15, 31],
            "clf__max_depth": [2, 3, 4],
            "clf__min_samples_leaf": [10, 20, 30],
            "clf__l2_regularization": [0.0, 1.0, 5.0],
            "clf__class_weight": [None, "balanced"],
        },
    },
}

# 4. Configuração de Validação Cruzada Aninhada (Nested CV)
inner_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
outer_cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=42)

best_models = {}

for name, cfg in search_spaces.items():
    pipe = Pipeline([("prep", prep), ("clf", cfg["estimator"])])

    # Busca interna otimizando ROC-AUC (n_jobs=1 aqui para evitar paralelismo aninhado)
    tuner = RandomizedSearchCV(
        estimator=pipe,
        param_distributions=cfg["param_distributions"],
        random_state=42,
        cv=inner_cv,
        scoring="roc_auc",
        n_jobs=1,
        n_iter=60,
        refit=True,
    )

    # Avaliação externa paralelizada nos 50 folds
    res = cross_validate(
        tuner,
        X,
        y,
        cv=outer_cv,
        scoring=("accuracy", "roc_auc", "f1", "precision", "recall"),
        n_jobs=-1,
    )

    auc = res["test_roc_auc"]
    print(
        f"{name:22s} | Acc: {res['test_accuracy'].mean():.3f} | "
        f"ROC-AUC: {auc.mean():.3f} ± {auc.std():.3f} | "
        f"F1: {res['test_f1'].mean():.3f} | "
        f"Recall: {res['test_recall'].mean():.3f}"
    )

    # Ajuste final no dataset completo para inspecionar os melhores hiperparâmetros
    tuner.n_jobs = -1
    tuner.fit(X, y)
    best_models[name] = tuner.best_estimator_
    print(f"  -> Melhores params ({name}): {tuner.best_params_}\n")