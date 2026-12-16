
# ============================================================
# ENTRENAMIENTO FINAL - ELLIPTIC++
# Transaction Illicit Classification
#
# Train:      timesteps 1-30
# Validation: timesteps 31-34
# Final fit:  timesteps 1-34
# Test:       timesteps 35-49
#
# Models:
#   1. Logistic Regression
#   2. Random Forest
#   3. XGBoost
#   4. LightGBM
#
# Positive class: 1 = illicit
# Excluded: class 3 = unknown
# ============================================================

from pathlib import Path
import json
import time
import warnings
import joblib

import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
    confusion_matrix,
    precision_recall_curve,
    classification_report
)

warnings.filterwarnings("ignore")

# ============================================================
# 1. CONFIGURACIÓN
# ============================================================

BASE = Path(__file__).resolve().parent

FEATURES_PATH = BASE / "txs_features.csv"
CLASSES_PATH = BASE / "txs_classes.csv"

OUT = BASE / "resultados_entrenamiento_final_transacciones"
MODELS_DIR = OUT / "models"
PREDICTIONS_DIR = OUT / "predictions"
IMPORTANCE_DIR = OUT / "feature_importance"

for folder in [OUT, MODELS_DIR, PREDICTIONS_DIR, IMPORTANCE_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42

TRAIN_MAX_STEP = 30
VAL_MIN_STEP = 31
VAL_MAX_STEP = 34
TEST_MIN_STEP = 35
TEST_MAX_STEP = 49

# ============================================================
# 2. IMPORTACIONES OPCIONALES
# ============================================================

try:
    from xgboost import XGBClassifier
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False
    print("AVISO: XGBoost no está instalado.")

try:
    from lightgbm import LGBMClassifier
    HAS_LIGHTGBM = True
except ImportError:
    HAS_LIGHTGBM = False
    print("AVISO: LightGBM no está instalado.")

# ============================================================
# 3. CARGA DE DATOS
# ============================================================

print("\n" + "=" * 75)
print("1. CARGA DE DATOS")
print("=" * 75)

tx = pd.read_csv(FEATURES_PATH, low_memory=False)
labels = pd.read_csv(CLASSES_PATH, low_memory=False)

tx.columns = tx.columns.astype(str).str.strip()
labels.columns = labels.columns.astype(str).str.strip()

tx["txId"] = tx["txId"].astype("string").str.strip()
labels["txId"] = labels["txId"].astype("string").str.strip()

if labels["txId"].duplicated().any():
    raise ValueError("Hay txId duplicados en txs_classes.csv")

if tx["txId"].duplicated().any():
    raise ValueError("Hay txId duplicados en txs_features.csv")

df = tx.merge(
    labels[["txId", "class"]],
    on="txId",
    how="inner",
    validate="one_to_one"
)

df["Time step"] = pd.to_numeric(df["Time step"], errors="coerce")
df["class"] = pd.to_numeric(df["class"], errors="coerce")

print("Features originales:", tx.shape)
print("Labels:", labels.shape)
print("Dataset unido:", df.shape)

print("\nDistribución de clases:")
print(df["class"].value_counts(dropna=False).sort_index())

# ============================================================
# 4. PREPARACIÓN DEL PROBLEMA SUPERVISADO
# ============================================================

# Excluir clase 3: unknown.
# Clase 1 = ilícita (positivo).
# Clase 2 = lícita (negativo).

df = df[df["class"].isin([1, 2])].copy()

df["target"] = (df["class"] == 1).astype(int)

# Excluir identificador, timestep y etiqueta.
# No se utiliza txId como predictor.
# No se utiliza class como predictor.
excluded = {"txId", "Time step", "class", "target"}

feature_cols = [
    col for col in df.columns
    if col not in excluded
]

# Convertir features a formato numérico.
X = df[feature_cols].apply(pd.to_numeric, errors="coerce")
y = df["target"].astype(int)
steps = df["Time step"]

# Eliminar columnas completamente vacías.
all_missing = X.columns[X.isna().all()].tolist()

if all_missing:
    print("\nColumnas completamente vacías eliminadas:", all_missing)
    X = X.drop(columns=all_missing)
    feature_cols = X.columns.tolist()

# Eliminar columnas constantes.
constant_cols = [
    col for col in X.columns
    if X[col].nunique(dropna=True) <= 1
]

if constant_cols:
    print("Columnas constantes eliminadas:", constant_cols)
    X = X.drop(columns=constant_cols)
    feature_cols = X.columns.tolist()

print("\nNúmero de features utilizadas:", len(feature_cols))
print("Positivos (ilícitas):", int(y.sum()))
print("Negativos (lícitas):", int((y == 0).sum()))
print("Prevalencia:", round(y.mean(), 5))

# ============================================================
# 5. SPLIT TEMPORAL
# ============================================================

train_mask = steps <= TRAIN_MAX_STEP

val_mask = (
    (steps >= VAL_MIN_STEP) &
    (steps <= VAL_MAX_STEP)
)

test_mask = (
    (steps >= TEST_MIN_STEP) &
    (steps <= TEST_MAX_STEP)
)

X_train = X.loc[train_mask]
y_train = y.loc[train_mask]

X_val = X.loc[val_mask]
y_val = y.loc[val_mask]

X_test = X.loc[test_mask]
y_test = y.loc[test_mask]

X_train_val = pd.concat([X_train, X_val])
y_train_val = pd.concat([y_train, y_val])

steps_train = steps.loc[train_mask]
steps_val = steps.loc[val_mask]
steps_test = steps.loc[test_mask]

def describe_split(name, X_part, y_part, step_part):
    print(
        f"{name:12s} | "
        f"N={len(X_part):7,} | "
        f"Ilícitas={int(y_part.sum()):6,} | "
        f"Lícitas={int((y_part == 0).sum()):7,} | "
        f"Prevalencia={y_part.mean():.4f} | "
        f"Steps={int(step_part.min())}-{int(step_part.max())}"
    )

print("\n" + "=" * 75)
print("2. PARTICIONES TEMPORALES")
print("=" * 75)

describe_split("TRAIN", X_train, y_train, steps_train)
describe_split("VALIDATION", X_val, y_val, steps_val)
describe_split("TRAIN+VAL", X_train_val, y_train_val,
               pd.concat([steps_train, steps_val]))
describe_split("TEST", X_test, y_test, steps_test)

if len(X_train) == 0 or len(X_val) == 0 or len(X_test) == 0:
    raise ValueError("Alguna partición está vacía.")

if y_train.nunique() != 2 or y_val.nunique() != 2 or y_test.nunique() != 2:
    raise ValueError("Alguna partición no contiene las dos clases.")

# ============================================================
# 6. MÉTRICAS Y UMBRAL
# ============================================================

def choose_threshold(y_true, probabilities):
    precision, recall, thresholds = precision_recall_curve(
        y_true, probabilities
    )

    if len(thresholds) == 0:
        return 0.5

    f1_values = (
        2 * precision[:-1] * recall[:-1] /
        (precision[:-1] + recall[:-1] + 1e-12)
    )

    best_idx = int(np.nanargmax(f1_values))
    return float(thresholds[best_idx])


def calculate_metrics(y_true, probabilities, threshold):
    predictions = (probabilities >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true, predictions, labels=[0, 1]
    ).ravel()

    return {
        "AP": float(average_precision_score(y_true, probabilities)),
        "ROC_AUC": float(roc_auc_score(y_true, probabilities)),
        "Precision": float(precision_score(
            y_true, predictions, zero_division=0
        )),
        "Recall": float(recall_score(
            y_true, predictions, zero_division=0
        )),
        "F1": float(f1_score(
            y_true, predictions, zero_division=0
        )),
        "Accuracy": float(accuracy_score(y_true, predictions)),
        "Threshold": float(threshold),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
    }


# ============================================================
# 7. DEFINICIÓN DE MODELOS
# ============================================================

positive = int(y_train.sum())
negative = int((y_train == 0).sum())
scale_pos_weight = negative / max(positive, 1)

models = {}

# Logistic Regression: imputación + escalado.
models["LogisticRegression"] = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(
        C=1.0,
        class_weight="balanced",
        max_iter=2000,
        solver="lbfgs",
        random_state=RANDOM_STATE
    ))
])

# Random Forest.
models["RandomForest"] = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("model", RandomForestClassifier(
        n_estimators=500,
        max_depth=None,
        min_samples_split=5,
        min_samples_leaf=2,
        max_features="sqrt",
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=RANDOM_STATE
    ))
])

# XGBoost.
if HAS_XGBOOST:
    models["XGBoost"] = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", XGBClassifier(
            n_estimators=600,
            max_depth=5,
            learning_rate=0.04,
            subsample=0.85,
            colsample_bytree=0.85,
            min_child_weight=3,
            reg_lambda=5,
            scale_pos_weight=scale_pos_weight,
            objective="binary:logistic",
            eval_metric="aucpr",
            tree_method="hist",
            n_jobs=-1,
            random_state=RANDOM_STATE
        ))
    ])

# LightGBM.
if HAS_LIGHTGBM:
    models["LightGBM"] = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", LGBMClassifier(
            n_estimators=700,
            learning_rate=0.03,
            num_leaves=31,
            max_depth=-1,
            min_child_samples=30,
            subsample=0.85,
            subsample_freq=1,
            colsample_bytree=0.85,
            reg_lambda=5,
            is_unbalance=True,
            verbosity=-1,
            n_jobs=-1,
            random_state=RANDOM_STATE
        ))
    ])

print("\n" + "=" * 75)
print("3. MODELOS")
print("=" * 75)

for name in models:
    print("-", name)

# ============================================================
# 8. ENTRENAMIENTO, VALIDACIÓN Y EVALUACIÓN FINAL
# ============================================================

results = []
validation_results = []
importance_results = []

for name, pipeline in models.items():

    print("\n" + "=" * 75)
    print("MODELO:", name)
    print("=" * 75)

    start = time.time()

    # --------------------------------------------------------
    # A. Entrenar solo con TRAIN
    # --------------------------------------------------------

    print("\nEntrenamiento inicial con timesteps 1-30...")

    pipeline.fit(X_train, y_train)

    val_probabilities = pipeline.predict_proba(X_val)[:, 1]

    # El umbral se elige exclusivamente con validation.
    threshold = choose_threshold(y_val, val_probabilities)

    val_metrics = calculate_metrics(
        y_val, val_probabilities, threshold
    )

    validation_results.append({
        "Model": name,
        **val_metrics
    })

    print("\nResultados VALIDATION:")
    for metric, value in val_metrics.items():
        print(f"{metric:15s}: {value}")

    # --------------------------------------------------------
    # B. Reentrenar con TRAIN + VALIDATION
    # --------------------------------------------------------

    print("\nReentrenamiento con timesteps 1-34...")

    pipeline.fit(X_train_val, y_train_val)

    # Guardar modelo final.
    model_path = MODELS_DIR / f"{name}.joblib"
    joblib.dump(pipeline, model_path)

    # --------------------------------------------------------
    # C. Evaluación TEST
    # --------------------------------------------------------

    print("Evaluación final con timesteps 35-49...")

    test_probabilities = pipeline.predict_proba(X_test)[:, 1]

    test_metrics = calculate_metrics(
        y_test,
        test_probabilities,
        threshold
    )

    results.append({
        "Model": name,
        **test_metrics,
        "Training_seconds": round(time.time() - start, 2)
    })

    print("\nResultados TEST:")
    for metric, value in test_metrics.items():
        print(f"{metric:15s}: {value}")

    # --------------------------------------------------------
    # D. Guardar predicciones
    # --------------------------------------------------------

    predictions = pd.DataFrame({
        "txId": df.loc[test_mask, "txId"].values,
        "Time step": steps_test.values,
        "y_true": y_test.values,
        "probability_illicit": test_probabilities,
        "prediction": (
            test_probabilities >= threshold
        ).astype(int)
    })

    predictions.to_csv(
        PREDICTIONS_DIR / f"{name}_test_predictions.csv",
        index=False
    )

    # --------------------------------------------------------
    # E. Feature importance
    # --------------------------------------------------------

    estimator = pipeline.named_steps["model"]

    if hasattr(estimator, "feature_importances_"):
        importances = estimator.feature_importances_

        importance_df = pd.DataFrame({
            "feature": feature_cols,
            "importance": importances
        }).sort_values("importance", ascending=False)

        importance_df.to_csv(
            IMPORTANCE_DIR / f"{name}_importance.csv",
            index=False
        )

        importance_results.append({
            "Model": name,
            "Top_feature": importance_df.iloc[0]["feature"],
            "Top_importance": float(
                importance_df.iloc[0]["importance"]
            )
        })

    elif hasattr(estimator, "coef_"):
        coefficients = estimator.coef_[0]

        importance_df = pd.DataFrame({
            "feature": feature_cols,
            "coefficient": coefficients,
            "absolute_coefficient": np.abs(coefficients)
        }).sort_values(
            "absolute_coefficient", ascending=False
        )

        importance_df.to_csv(
            IMPORTANCE_DIR / f"{name}_coefficients.csv",
            index=False
        )

    print("\nModelo guardado:", model_path)

# ============================================================
# 9. COMPARACIÓN FINAL
# ============================================================

results_df = pd.DataFrame(results)
validation_df = pd.DataFrame(validation_results)

results_df = results_df.sort_values("AP", ascending=False)
validation_df = validation_df.sort_values("AP", ascending=False)

results_df.to_csv(OUT / "metricas_test.csv", index=False)
validation_df.to_csv(OUT / "metricas_validation.csv", index=False)

print("\n" + "=" * 75)
print("4. COMPARACIÓN FINAL - TEST")
print("=" * 75)

print(
    results_df[
        [
            "Model", "AP", "ROC_AUC",
            "Precision", "Recall", "F1",
            "Threshold", "TN", "FP", "FN", "TP"
        ]
    ].to_string(index=False)
)

print("\n" + "=" * 75)
print("5. COMPARACIÓN - VALIDATION")
print("=" * 75)

print(
    validation_df[
        [
            "Model", "AP", "ROC_AUC",
            "Precision", "Recall", "F1",
            "Threshold"
        ]
    ].to_string(index=False)
)

# ============================================================
# 10. MEJOR MODELO SEGÚN AP EN TEST
# ============================================================

best = results_df.iloc[0]

summary = {
    "protocol": {
        "train": "Timesteps 1-30",
        "validation": "Timesteps 31-34",
        "final_training": "Timesteps 1-34",
        "test": "Timesteps 35-49",
        "positive_class": 1,
        "negative_class": 2,
        "unknown_class_excluded": True,
        "feature_count": len(feature_cols),
        "features": feature_cols,
        "threshold_selection": "Maximum F1 on validation",
        "test_used_for_model_selection": False
    },
    "best_model_by_test_AP": best.to_dict(),
    "test_results": results
}

with open(
    OUT / "resumen_entrenamiento.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(summary, f, indent=4, ensure_ascii=False, default=str)

print("\n" + "=" * 75)
print("ENTRENAMIENTO FINALIZADO")
print("=" * 75)

print("Mejor modelo por AP:", best["Model"])
print("AP:", round(best["AP"], 6))
print("ROC-AUC:", round(best["ROC_AUC"], 6))
print("F1:", round(best["F1"], 6))

print("\nResultados guardados en:")
print(OUT.resolve())

print("\nArchivos:")
print("- metricas_test.csv")
print("- metricas_validation.csv")
print("- resumen_entrenamiento.json")
print("- models/")
print("- predictions/")
print("- feature_importance/")
