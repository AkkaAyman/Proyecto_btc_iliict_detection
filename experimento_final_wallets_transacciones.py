
# ============================================================
# EXPERIMENTO FINAL:
# CLASIFICACION DE TRANSACCIONES + FEATURES DE WALLETS
#
# A: 182 features originales
# B: 182 originales + features agregadas de wallets
#
# Split temporal:
# Train:      steps 1-30
# Validation: steps 31-34
# Test:       steps 35-49
# ============================================================

from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)
from sklearn.ensemble import RandomForestClassifier

from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

warnings.filterwarnings("ignore", category=FutureWarning)

# ============================================================
# 0. CONFIGURACION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

TX_FEATURES_PATH = BASE_DIR / "txs_features.csv"
TX_LABELS_PATH = BASE_DIR / "txs_classes.csv"

# Si el archivo generado tiene otro nombre, escribe aquí
# su ruta exacta. Ejemplo:
# WALLET_FEATURES_PATH = BASE_DIR / "output" / "features_wallet_to_transaction.parquet"
WALLET_FEATURES_PATH = (
    BASE_DIR
    / "features_wallet_transaction"
    / "wallet_transaction_features.parquet"
)
OUTPUT_DIR = BASE_DIR / "resultados_experimento_final_wallets"
OUTPUT_DIR.mkdir(exist_ok=True)

RANDOM_STATE = 42

# ============================================================
# 1. UTILIDADES
# ============================================================

def normalize_id(series):
    """Normaliza IDs numéricos para facilitar los joins."""
    s = series.astype(str).str.strip()

    def clean(x):
        if x.endswith(".0"):
            return x[:-2]
        return x

    return s.map(clean)


def find_wallet_file():
    """Busca automáticamente el archivo de features generado."""

    if WALLET_FEATURES_PATH is not None:
        p = Path(WALLET_FEATURES_PATH)
        if not p.exists():
            raise FileNotFoundError(f"No existe: {p}")
        return p

    preferred = [
        BASE_DIR / "features_wallet_to_transaction.parquet",
        BASE_DIR / "features_wallet_to_transaction.csv",
        BASE_DIR / "output" / "features_wallet_to_transaction.parquet",
        BASE_DIR / "output" / "features_wallet_to_transaction.csv",
    ]

    for p in preferred:
        if p.exists():
            return p

    candidates = []

    for ext in ("*.parquet", "*.csv"):
        for p in BASE_DIR.rglob(ext):
            name = p.stem.lower()

            if "wallet" in name and "transaction" in name:
                candidates.append(p)

    candidates = list(dict.fromkeys(candidates))

    if len(candidates) == 1:
        return candidates[0]

    if len(candidates) == 0:
        raise FileNotFoundError(
            "No encuentro el archivo de features de wallets. "
            "Indica su ruta en WALLET_FEATURES_PATH."
        )

    print("\nArchivos candidatos encontrados:")
    for p in candidates:
        print(" -", p)

    raise RuntimeError(
        "Hay varios archivos candidatos. "
        "Indica el correcto en WALLET_FEATURES_PATH."
    )


def read_table(path):
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path, low_memory=False)


def remove_leakage_columns(df):
    """Elimina columnas que puedan contener etiquetas o IDs."""

    forbidden = [
        "class",
        "label",
        "illicit",
        "licit",
        "target",
        "ground_truth",
        "wallet_id",
        "address_id",
        "txid",
    ]

    cols = []

    for c in df.columns:
        name = str(c).lower()

        if any(term in name for term in forbidden):
            continue

        cols.append(c)

    return df[cols].copy()


def calculate_metrics(y_true, probabilities, threshold):
    predictions = (probabilities >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    ).ravel()

    return {
        "AP": average_precision_score(y_true, probabilities),
        "ROC_AUC": roc_auc_score(y_true, probabilities),
        "Precision": precision_score(
            y_true, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_true, predictions, zero_division=0
        ),
        "F1": f1_score(
            y_true, predictions, zero_division=0
        ),
        "Threshold": float(threshold),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
    }


def best_f1_threshold(y_true, probabilities):
    thresholds = np.linspace(0.01, 0.99, 199)

    results = []

    for threshold in thresholds:
        pred = (probabilities >= threshold).astype(int)

        results.append(
            f1_score(y_true, pred, zero_division=0)
        )

    return float(thresholds[np.argmax(results)])


# ============================================================
# 2. CARGA DE DATOS
# ============================================================

print("=" * 75)
print("1. CARGA DE DATOS")
print("=" * 75)

tx = pd.read_csv(TX_FEATURES_PATH, low_memory=False)
labels = pd.read_csv(TX_LABELS_PATH, low_memory=False)

wallet_path = find_wallet_file()
wallet = read_table(wallet_path)

print("Transactions:", tx.shape)
print("Labels:", labels.shape)
print("Wallet features:", wallet.shape)
print("Wallet file:", wallet_path)

for df in (tx, labels, wallet):
    if "txId" not in df.columns:
        raise ValueError("Falta la columna txId en uno de los archivos.")

    df["txId"] = normalize_id(df["txId"])

if tx["txId"].duplicated().any():
    raise ValueError("Hay txId duplicados en txs_features.")

if labels["txId"].duplicated().any():
    raise ValueError("Hay txId duplicados en txs_classes.")

if wallet["txId"].duplicated().any():
    raise ValueError("Hay txId duplicados en las features de wallets.")

# ============================================================
# 3. CONSTRUCCION DEL DATASET ORIGINAL
# ============================================================

print("\n" + "=" * 75)
print("2. DATASET ORIGINAL")
print("=" * 75)

df = tx.merge(
    labels[["txId", "class"]],
    on="txId",
    how="inner",
    validate="one_to_one"
)

df = df[df["class"].isin([1, 2])].copy()

df["y"] = (df["class"] == 1).astype(int)

print("Dataset supervisado:", df.shape)
print("Ilícitas:", int(df["y"].sum()))
print("Lícitas:", int((df["y"] == 0).sum()))
print("Prevalencia:", round(df["y"].mean(), 5))

if "Time step" not in df.columns:
    raise ValueError("No existe Time step en txs_features.")

# ============================================================
# 4. FEATURES ORIGINALES
# ============================================================

original_features = [
    c for c in tx.columns
    if c not in ["txId", "Time step"]
]

original_features = remove_leakage_columns(
    pd.DataFrame(columns=original_features)
).columns.tolist()

# ============================================================
# 5. FEATURES DE WALLETS
# ============================================================

print("\n" + "=" * 75)
print("3. INTEGRACION DE FEATURES DE WALLETS")
print("=" * 75)

wallet_features = wallet.drop(columns=["Time step"], errors="ignore")
wallet_features = remove_leakage_columns(wallet_features)

wallet_columns = [
    c for c in wallet_features.columns
    if c != "txId"
]

# Convertir variables a numéricas
for c in wallet_columns:
    wallet_features[c] = pd.to_numeric(
        wallet_features[c],
        errors="coerce"
    )

# Eliminar columnas completamente vacías
wallet_columns = [
    c for c in wallet_columns
    if wallet_features[c].notna().any()
]

wallet_features = wallet_features[
    ["txId"] + wallet_columns
]

print("Features originales:", len(original_features))
print("Features de wallets:", len(wallet_columns))

df = df.merge(
    wallet_features,
    on="txId",
    how="left",
    validate="one_to_one"
)

print("Dataset tras integración:", df.shape)

missing_wallet = df[wallet_columns].isna().all(axis=1).sum()

print("Transacciones sin features de wallets:", missing_wallet)

# ============================================================
# 6. SPLIT TEMPORAL
# ============================================================

print("\n" + "=" * 75)
print("4. PARTICION TEMPORAL")
print("=" * 75)

train = df[df["Time step"].between(1, 30)].copy()
val = df[df["Time step"].between(31, 34)].copy()
test = df[df["Time step"].between(35, 49)].copy()

print("Train:", train.shape)
print("Validation:", val.shape)
print("Test:", test.shape)

for name, part in [
    ("TRAIN", train),
    ("VALIDATION", val),
    ("TEST", test)
]:
    print(
        name,
        "| ilícitas:", int(part["y"].sum()),
        "| lícitas:", int((part["y"] == 0).sum()),
        "| prevalencia:", round(part["y"].mean(), 5)
    )

# ============================================================
# 7. DEFINICION DE EXPERIMENTOS
# ============================================================

experiments = {
    "A_original": original_features,
    "B_original_wallets": original_features + wallet_columns,
}

# Comprobación de nombres repetidos
for name, features in experiments.items():
    if len(features) != len(set(features)):
        raise ValueError(f"Features duplicadas en {name}")

# ============================================================
# 8. MODELOS
# ============================================================

def get_models(y_train):
    positives = int(y_train.sum())
    negatives = len(y_train) - positives
    scale = negatives / max(positives, 1)

    return {
        "RandomForest": RandomForestClassifier(
            n_estimators=500,
            max_depth=None,
            min_samples_leaf=2,
            max_features="sqrt",
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=RANDOM_STATE
        ),

        "XGBoost": XGBClassifier(
            n_estimators=700,
            max_depth=5,
            learning_rate=0.04,
            subsample=0.85,
            colsample_bytree=0.85,
            min_child_weight=3,
            reg_lambda=2,
            scale_pos_weight=scale,
            objective="binary:logistic",
            eval_metric="aucpr",
            tree_method="hist",
            n_jobs=-1,
            random_state=RANDOM_STATE
        ),

        "LightGBM": LGBMClassifier(
            n_estimators=700,
            learning_rate=0.04,
            num_leaves=31,
            max_depth=-1,
            min_child_samples=30,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_lambda=2,
            scale_pos_weight=scale,
            verbosity=-1,
            n_jobs=-1,
            random_state=RANDOM_STATE
        )
    }


# ============================================================
# 9. ENTRENAMIENTO Y EVALUACION
# ============================================================

print("\n" + "=" * 75)
print("5. ENTRENAMIENTO FINAL")
print("=" * 75)

all_results = []
all_importances = []

for experiment_name, features in experiments.items():

    print("\n" + "#" * 75)
    print("EXPERIMENTO:", experiment_name)
    print("Número de features:", len(features))
    print("#" * 75)

    X_train = train[features].apply(
        pd.to_numeric, errors="coerce"
    )
    X_val = val[features].apply(
        pd.to_numeric, errors="coerce"
    )
    X_trainval = pd.concat(
        [X_train, X_val],
        axis=0
    )
    X_test = test[features].apply(
        pd.to_numeric, errors="coerce"
    )

    y_train = train["y"].to_numpy()
    y_val = val["y"].to_numpy()
    y_trainval = trainval_y = pd.concat(
        [train["y"], val["y"]]
    ).to_numpy()
    y_test = test["y"].to_numpy()

    # Eliminar variables completamente vacías en train
    valid_columns = [
        c for c in features
        if X_train[c].notna().any()
    ]

    X_train = X_train[valid_columns]
    X_val = X_val[valid_columns]
    X_trainval = X_trainval[valid_columns]
    X_test = X_test[valid_columns]

    # Imputación ajustada exclusivamente con TRAIN
    imputer = SimpleImputer(strategy="median")

    X_train_imp = imputer.fit_transform(X_train)
    X_val_imp = imputer.transform(X_val)

    models = get_models(y_train)

    for model_name, model in models.items():

        print(f"\nEntrenando {model_name}...")

        model.fit(X_train_imp, y_train)

        # Umbral seleccionado en validation
        val_prob = model.predict_proba(X_val_imp)[:, 1]
        threshold = best_f1_threshold(y_val, val_prob)

        validation_metrics = calculate_metrics(
            y_val, val_prob, threshold
        )

        # Reentrenamiento con train + validation
        final_imputer = SimpleImputer(strategy="median")

        X_trainval_imp = final_imputer.fit_transform(
            X_trainval
        )
        X_test_imp = final_imputer.transform(X_test)

        final_model = get_models(y_trainval)[model_name]
        final_model.fit(X_trainval_imp, y_trainval)

        test_prob = final_model.predict_proba(X_test_imp)[:, 1]

        test_metrics = calculate_metrics(
            y_test, test_prob, threshold
        )

        print("\nVALIDATION:")
        for k, v in validation_metrics.items():
            print(f"  {k}: {v:.6f}" if isinstance(v, float)
                  else f"  {k}: {v}")

        print("\nTEST:")
        for k, v in test_metrics.items():
            print(f"  {k}: {v:.6f}" if isinstance(v, float)
                  else f"  {k}: {v}")

        all_results.append({
            "Experiment": experiment_name,
            "Model": model_name,
            "N_features": len(valid_columns),
            **{
                f"VAL_{k}": v
                for k, v in validation_metrics.items()
            },
            **{
                f"TEST_{k}": v
                for k, v in test_metrics.items()
            }
        })

        # Guardar predicciones
        predictions = pd.DataFrame({
            "txId": test["txId"].values,
            "Time step": test["Time step"].values,
            "y_true": y_test,
            "probability": test_prob,
            "prediction": (test_prob >= threshold).astype(int)
        })

        predictions.to_csv(
            OUTPUT_DIR /
            f"predicciones_{experiment_name}_{model_name}.csv",
            index=False
        )

        # Guardar importancia
        if hasattr(final_model, "feature_importances_"):
            importance = pd.DataFrame({
                "feature": valid_columns,
                "importance": final_model.feature_importances_
            }).sort_values(
                "importance", ascending=False
            )

            importance["Experiment"] = experiment_name
            importance["Model"] = model_name

            all_importances.append(importance)

        # Guardar modelo e imputador
        import joblib

        joblib.dump(
            final_model,
            OUTPUT_DIR /
            f"modelo_{experiment_name}_{model_name}.joblib"
        )

        joblib.dump(
            final_imputer,
            OUTPUT_DIR /
            f"imputador_{experiment_name}_{model_name}.joblib"
        )


# ============================================================
# 10. RESULTADOS COMPARATIVOS
# ============================================================

print("\n" + "=" * 75)
print("6. COMPARACION FINAL")
print("=" * 75)

results = pd.DataFrame(all_results)

results = results.sort_values(
    ["TEST_AP", "TEST_F1"],
    ascending=False
)

results.to_csv(
    OUTPUT_DIR / "comparacion_final.csv",
    index=False
)

print(
    results[
        [
            "Experiment",
            "Model",
            "N_features",
            "TEST_AP",
            "TEST_ROC_AUC",
            "TEST_Precision",
            "TEST_Recall",
            "TEST_F1"
        ]
    ].to_string(index=False)
)

# ============================================================
# 11. IMPORTANCIA DE VARIABLES
# ============================================================

if all_importances:
    importance_df = pd.concat(
        all_importances,
        ignore_index=True
    )

    importance_df.to_csv(
        OUTPUT_DIR / "importancia_features.csv",
        index=False
    )

# ============================================================
# 12. RESUMEN
# ============================================================

summary = {
    "wallet_features_file": str(wallet_path),
    "original_features": len(original_features),
    "wallet_features": len(wallet_columns),
    "transactions_original": int(len(tx)),
    "transactions_supervised": int(len(df)),
    "transactions_without_wallet_features": int(missing_wallet),
    "train_size": int(len(train)),
    "validation_size": int(len(val)),
    "test_size": int(len(test)),
    "experiments": list(experiments.keys()),
    "best_result": results.iloc[0].to_dict()
}

with open(
    OUTPUT_DIR / "resumen_final.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(
        summary,
        f,
        indent=4,
        ensure_ascii=False,
        default=str
    )

print("\n" + "=" * 75)
print("EXPERIMENTO FINAL COMPLETADO")
print("=" * 75)
print("Resultados guardados en:", OUTPUT_DIR)
print("Comparación:", OUTPUT_DIR / "comparacion_final.csv")
print("Resumen:", OUTPUT_DIR / "resumen_final.json")
