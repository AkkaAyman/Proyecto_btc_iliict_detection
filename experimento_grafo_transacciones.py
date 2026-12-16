
from pathlib import Path
import json
import warnings

import joblib
import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    precision_recall_curve
)

from lightgbm import LGBMClassifier

warnings.filterwarnings("ignore")

# ============================================================
# CONFIGURACIÓN
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "output" / "transaction_graph_experiments"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42

FEATURES_FILE = BASE_DIR / "txs_features.csv"
CLASSES_FILE = BASE_DIR / "txs_classes.csv"
EDGES_FILE = BASE_DIR / "txs_edgelist.csv"


def section(title):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


# ============================================================
# 1. CARGA DE DATOS
# ============================================================

section("1. CARGA DE DATOS")

features = pd.read_csv(FEATURES_FILE)
classes = pd.read_csv(CLASSES_FILE)
edges = pd.read_csv(EDGES_FILE)

features["txId"] = pd.to_numeric(features["txId"])
classes["txId"] = pd.to_numeric(classes["txId"])

edges["txId1"] = pd.to_numeric(edges["txId1"])
edges["txId2"] = pd.to_numeric(edges["txId2"])

features["Time step"] = pd.to_numeric(
    features["Time step"], errors="coerce"
)

print("Features:", features.shape)
print("Classes:", classes.shape)
print("Edges:", edges.shape)

if features["txId"].duplicated().any():
    raise ValueError("Hay txId duplicados en txs_features.csv")

if classes["txId"].duplicated().any():
    raise ValueError("Hay txId duplicados en txs_classes.csv")

# Identificar las 182 características originales.
original_features = [
    c for c in features.columns
    if c.startswith("Local_feature_")
    or c.startswith("Aggregate_feature_")
    or c in [
        "in_txs_degree",
        "out_txs_degree",
        "total_BTC",
        "fees",
        "size",
        "num_input_addresses",
        "num_output_addresses",
        "in_BTC_min",
        "in_BTC_max",
        "in_BTC_mean",
        "in_BTC_median",
        "in_BTC_total",
        "out_BTC_min",
        "out_BTC_max",
        "out_BTC_mean",
        "out_BTC_median",
        "out_BTC_total"
    ]
]

if len(original_features) != 182:
    raise ValueError(
        f"Esperábamos 182 características originales, "
        f"pero encontramos {len(original_features)}"
    )

local_features = [
    c for c in features.columns
    if c.startswith("Local_feature_")
]

print("Características originales:", len(original_features))
print("Características Local:", len(local_features))

# ============================================================
# 2. CONSTRUCCIÓN DE CARACTERÍSTICAS DEL GRAFO
# ============================================================

section("2. CONSTRUCCIÓN DE CARACTERÍSTICAS DEL GRAFO")

# La arista txId1 -> txId2 representa flujo desde txId1
# hacia txId2. Tratamos txId1 como transacción precedente.

time_info = features[["txId", "Time step"]].copy()

source_time = time_info.rename(columns={
    "txId": "txId1",
    "Time step": "source_step"
})

target_time = time_info.rename(columns={
    "txId": "txId2",
    "Time step": "target_step"
})

graph_edges = edges.merge(
    source_time, on="txId1", how="inner"
)

graph_edges = graph_edges.merge(
    target_time, on="txId2", how="inner"
)

print("Aristas originales:", len(graph_edges))

# Sólo utilizamos conexiones cuyo origen no sea posterior
# al timestep de la transacción destino.
graph_edges = graph_edges[
    graph_edges["source_step"] <= graph_edges["target_step"]
].copy()

graph_edges["step_gap"] = (
    graph_edges["target_step"] - graph_edges["source_step"]
)

print("Aristas temporales utilizables:", len(graph_edges))

# Incorporamos las características Local de los predecesores.
# No utilizamos sus etiquetas.

source_features = features[
    ["txId"] + local_features
].copy()

source_features = source_features.rename(
    columns={"txId": "txId1"}
)

graph_edges = graph_edges.merge(
    source_features,
    on="txId1",
    how="left"
)

# Agregación de las transacciones precedentes por transacción destino.
aggregation = {
    "txId1": ["count", "nunique"],
    "step_gap": ["mean", "min", "max"]
}

for col in local_features:
    aggregation[col] = "mean"

graph_aggregated = graph_edges.groupby("txId2").agg(
    aggregation
)

# Aplanar nombres de columnas.
new_columns = []

for col in graph_aggregated.columns:
    original_name, operation = col

    if original_name == "txId1":
        if operation == "count":
            new_columns.append("g_past_in_degree")
        else:
            new_columns.append("g_unique_predecessors")

    elif original_name == "step_gap":
        new_columns.append(f"g_predecessor_gap_{operation}")

    else:
        new_columns.append(
            f"g_predecessor_mean_{original_name}"
        )

graph_aggregated.columns = new_columns

graph_aggregated = graph_aggregated.reset_index()

graph_aggregated = graph_aggregated.rename(
    columns={"txId2": "txId"}
)

# Tabla completa: transacciones sin predecesores tendrán NaN.
graph_features = features[["txId"]].merge(
    graph_aggregated,
    on="txId",
    how="left"
)

# Las transacciones sin conexiones previas tienen grado cero.
for col in [
    "g_past_in_degree",
    "g_unique_predecessors"
]:
    graph_features[col] = graph_features[col].fillna(0)

graph_features.to_csv(
    OUTPUT_DIR / "transaction_graph_features.csv",
    index=False
)

graph_columns = [
    c for c in graph_features.columns if c != "txId"
]

print("Características nuevas del grafo:", len(graph_columns))
print("Transacciones con predecesores:",
      int((graph_features["g_past_in_degree"] > 0).sum()))
print("Transacciones sin predecesores:",
      int((graph_features["g_past_in_degree"] == 0).sum()))

# ============================================================
# 3. CONSTRUCCIÓN DEL DATASET
# ============================================================

section("3. CONSTRUCCIÓN DEL DATASET")

df = features.merge(
    classes[["txId", "class"]],
    on="txId",
    how="inner"
)

df = df.merge(
    graph_features,
    on="txId",
    how="left"
)

# Sólo clasificación supervisada:
# class 1 = ilícita
# class 2 = lícita
# class 3 = desconocida, se excluye.

df = df[df["class"].isin([1, 2])].copy()

df["target"] = (df["class"] == 1).astype(int)

print("Dataset supervisado:", df.shape)
print("Ilícitas:", int(df["target"].sum()))
print("Lícitas:", int((df["target"] == 0).sum()))

# Familias comparables.
experiments = {
    "A_ORIGINAL_182": original_features,
    "B_ORIGINAL_PLUS_GRAPH": original_features + graph_columns
}

print("\nFamilias experimentales:")

for name, cols in experiments.items():
    print(f"{name}: {len(cols)} características")

# ============================================================
# 4. PARTICIONES TEMPORALES
# ============================================================

section("4. PARTICIONES TEMPORALES")

train = df[df["Time step"] <= 30].copy()

validation = df[
    (df["Time step"] >= 31) &
    (df["Time step"] <= 34)
].copy()

test = df[df["Time step"] >= 35].copy()

# Comprobación de particiones.
for name, part in [
    ("TRAIN", train),
    ("VALIDATION", validation),
    ("TEST", test)
]:
    print(
        f"{name}: {len(part)} | "
        f"Ilícitas: {int(part['target'].sum())} | "
        f"Lícitas: {int((part['target'] == 0).sum())} | "
        f"Prevalencia: {part['target'].mean():.4f}"
    )

# ============================================================
# 5. MODELOS
# ============================================================

def create_models(y_train):

    positives = int(y_train.sum())
    negatives = int((y_train == 0).sum())

    scale_pos_weight = negatives / max(positives, 1)

    return {
        "RandomForest": RandomForestClassifier(
            n_estimators=400,
            max_depth=None,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=RANDOM_STATE
        ),

        "LightGBM": LGBMClassifier(
            n_estimators=500,
            learning_rate=0.03,
            num_leaves=31,
            max_depth=-1,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_lambda=1.0,
            scale_pos_weight=scale_pos_weight,
            verbosity=-1,
            n_jobs=-1,
            random_state=RANDOM_STATE
        )
    }


def best_f1_threshold(y_true, probabilities):

    precision, recall, thresholds = precision_recall_curve(
        y_true, probabilities
    )

    if len(thresholds) == 0:
        return 0.5

    p = precision[:-1]
    r = recall[:-1]

    f1_values = 2 * p * r / (p + r + 1e-12)

    return float(thresholds[np.argmax(f1_values)])


def evaluate(y_true, probabilities, threshold):

    predictions = (probabilities >= threshold).astype(int)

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
        "threshold": threshold
    }


# ============================================================
# 6. ENTRENAMIENTO Y COMPARACIÓN
# ============================================================

section("5. ENTRENAMIENTO Y COMPARACIÓN")

results = []
saved_models = {}
all_predictions = []

y_train = train["target"].to_numpy()
y_val = validation["target"].to_numpy()
y_test = test["target"].to_numpy()

for family_name, columns in experiments.items():

    print("\n" + "#" * 65)
    print(f"EXPERIMENTO: {family_name}")
    print("Número de características:", len(columns))
    print("#" * 65)

    X_train = train[columns].apply(
        pd.to_numeric, errors="coerce"
    )

    X_val = validation[columns].apply(
        pd.to_numeric, errors="coerce"
    )

    X_test = test[columns].apply(
        pd.to_numeric, errors="coerce"
    )

    # Eliminar columnas completamente vacías en TRAIN.
    # Esta decisión se toma sólo con train.
    usable_columns = X_train.columns[
        X_train.notna().any()
    ].tolist()

    X_train = X_train[usable_columns]
    X_val = X_val[usable_columns]
    X_test = X_test[usable_columns]

    print("Características utilizables:", len(usable_columns))

    models = create_models(y_train)

    for model_name, model in models.items():

        print(f"\nEntrenando {model_name}...")

        # La imputación aprende las medianas exclusivamente en TRAIN.
        pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", model)
        ])

        pipeline.fit(X_train, y_train)

        val_probabilities = pipeline.predict_proba(X_val)[:, 1]
        threshold = best_f1_threshold(
            y_val, val_probabilities
        )

        test_probabilities = pipeline.predict_proba(X_test)[:, 1]

        metrics = evaluate(
            y_test, test_probabilities, threshold
        )

        row = {
            "experiment": family_name,
            "model": model_name,
            "n_features": len(usable_columns),
            **metrics
        }

        results.append(row)

        print(
            f"TEST AP={metrics['AP']:.4f} | "
            f"AUC={metrics['ROC_AUC']:.4f} | "
            f"P={metrics['Precision']:.4f} | "
            f"R={metrics['Recall']:.4f} | "
            f"F1={metrics['F1']:.4f} | "
            f"Threshold={threshold:.4f}"
        )

        key = f"{family_name}_{model_name}"

        saved_models[key] = pipeline

        # Guardar predicciones del test.
        pred_df = pd.DataFrame({
            "txId": test["txId"].to_numpy(),
            "Time step": test["Time step"].to_numpy(),
            "y_true": y_test,
            "probability_illicit": test_probabilities,
            "prediction": (
                test_probabilities >= threshold
            ).astype(int)
        })

        pred_df["experiment"] = family_name
        pred_df["model"] = model_name

        all_predictions.append(pred_df)

        # Importancia de características.
        fitted_model = pipeline.named_steps["model"]

        if hasattr(fitted_model, "feature_importances_"):

            importance = pd.DataFrame({
                "feature": usable_columns,
                "importance": fitted_model.feature_importances_
            }).sort_values(
                "importance", ascending=False
            )

            importance.to_csv(
                OUTPUT_DIR / f"importance_{key}.csv",
                index=False
            )

# ============================================================
# 7. RESULTADOS FINALES
# ============================================================

section("6. RESULTADOS FINALES")

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    "AP", ascending=False
)

print(results_df.to_string(index=False))

results_df.to_csv(
    OUTPUT_DIR / "results_comparison.csv",
    index=False
)

predictions_df = pd.concat(
    all_predictions, ignore_index=True
)

predictions_df.to_csv(
    OUTPUT_DIR / "test_predictions.csv",
    index=False
)

# Mejor modelo según AP.
best_row = results_df.iloc[0]

best_key = (
    f"{best_row['experiment']}_{best_row['model']}"
)

joblib.dump(
    saved_models[best_key],
    OUTPUT_DIR / "best_graph_transaction_model.joblib"
)

# Guardar configuración del mejor modelo.
summary = {
    "best_experiment": str(best_row["experiment"]),
    "best_model": str(best_row["model"]),
    "n_features": int(best_row["n_features"]),
    "AP": float(best_row["AP"]),
    "ROC_AUC": float(best_row["ROC_AUC"]),
    "Precision": float(best_row["Precision"]),
    "Recall": float(best_row["Recall"]),
    "F1": float(best_row["F1"]),
    "threshold": float(best_row["threshold"]),
    "graph_features": graph_columns
}

with open(
    OUTPUT_DIR / "experiment_summary.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(summary, f, indent=4, ensure_ascii=False)

section("EXPERIMENTO FINALIZADO")

print("Resultados:", OUTPUT_DIR)
print("Mejor experimento:", best_key)
print("Mejor AP:", round(best_row["AP"], 4))
print("Mejor ROC-AUC:", round(best_row["ROC_AUC"], 4))
print("Mejor F1:", round(best_row["F1"], 4))
