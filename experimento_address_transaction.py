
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
# CONFIGURACION
# ============================================================

BASE = Path(__file__).resolve().parent

OUT = BASE / "output" / "address_transaction_experiments"
OUT.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42

FILES = {
    "features": BASE / "txs_features.csv",
    "classes": BASE / "txs_classes.csv",
    "addr_tx": BASE / "AddrTx_edgelist.csv",
    "tx_addr": BASE / "TxAddr_edgelist.csv",
}


def section(title):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


# ============================================================
# 1. CARGA
# ============================================================

section("1. CARGA DE DATOS")

features = pd.read_csv(FILES["features"])
classes = pd.read_csv(FILES["classes"])
addr_tx = pd.read_csv(FILES["addr_tx"])
tx_addr = pd.read_csv(FILES["tx_addr"])

features["txId"] = pd.to_numeric(features["txId"])
classes["txId"] = pd.to_numeric(classes["txId"])

features["Time step"] = pd.to_numeric(
    features["Time step"], errors="coerce"
)

addr_tx["txId"] = pd.to_numeric(addr_tx["txId"])
tx_addr["txId"] = pd.to_numeric(tx_addr["txId"])

# Normalizar direcciones como texto para evitar
# incompatibilidades entre tipos de datos.
addr_tx["input_address"] = (
    addr_tx["input_address"].astype(str)
)

tx_addr["output_address"] = (
    tx_addr["output_address"].astype(str)
)

print("Transactions:", features.shape)
print("Classes:", classes.shape)
print("Input address -> transaction:", addr_tx.shape)
print("Transaction -> output address:", tx_addr.shape)

if features["txId"].duplicated().any():
    raise ValueError("txId duplicados en features")

if addr_tx.duplicated().any():
    raise ValueError("Aristas duplicadas en AddrTx")

if tx_addr.duplicated().any():
    raise ValueError("Aristas duplicadas en TxAddr")


# ============================================================
# 2. IDENTIFICAR LAS 182 CARACTERISTICAS ORIGINALES
# ============================================================

section("2. CARACTERISTICAS ORIGINALES")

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
        f"Se esperaban 182 features y hay {len(original_features)}"
    )

print("Originales:", len(original_features))


# ============================================================
# 3. CONSTRUIR GRAFO BIPARTITO
# ============================================================

section("3. CONSTRUCCION DEL GRAFO ADDRESS-TRANSACTION")

# AddrTx:
# address -> transaction (direcciones de entrada)

inputs = addr_tx.rename(
    columns={"input_address": "address"}
)[["address", "txId"]].copy()

inputs["role"] = "input"

# TxAddr:
# transaction -> address (direcciones de salida)

outputs = tx_addr.rename(
    columns={"output_address": "address"}
)[["address", "txId"]].copy()

outputs["role"] = "output"

# Participaciones de direcciones en transacciones.
participants = pd.concat(
    [inputs, outputs],
    ignore_index=True
)

print("Participaciones totales:", len(participants))
print("Direcciones únicas:", participants["address"].nunique())

# Asociar cada transacción a su timestep.
time_info = features[["txId", "Time step"]].copy()

participants = participants.merge(
    time_info,
    on="txId",
    how="inner",
    validate="many_to_one"
)

if participants["Time step"].isna().any():
    raise ValueError("Hay participaciones sin timestep")

participants["Time step"] = participants[
    "Time step"
].astype(int)


# ============================================================
# 4. CARACTERISTICAS DE PARTICIPACION POR TRANSACCION
# ============================================================

section("4. CARACTERISTICAS DE ENTRADA Y SALIDA")

input_counts = (
    inputs.groupby("txId")["address"]
    .agg(
        at_input_address_count="count",
        at_input_unique_addresses="nunique"
    )
    .reset_index()
)

output_counts = (
    outputs.groupby("txId")["address"]
    .agg(
        at_output_address_count="count",
        at_output_unique_addresses="nunique"
    )
    .reset_index()
)

topology = features[["txId"]][["txId"]].copy()

topology = topology.merge(
    input_counts, on="txId", how="left"
)

topology = topology.merge(
    output_counts, on="txId", how="left"
)

count_columns = [
    "at_input_address_count",
    "at_input_unique_addresses",
    "at_output_address_count",
    "at_output_unique_addresses"
]

topology[count_columns] = topology[count_columns].fillna(0)

topology["at_input_output_ratio"] = (
    topology["at_input_address_count"]
    / (topology["at_output_address_count"] + 1)
)

print("Transacciones con entradas:",
      int((topology["at_input_address_count"] > 0).sum()))

print("Transacciones con salidas:",
      int((topology["at_output_address_count"] > 0).sum()))

# Comparar con las variables Augmented existentes.
if "num_input_addresses" in features.columns:
    comparison = topology.merge(
        features[["txId", "num_input_addresses"]],
        on="txId"
    )

    difference = (
        comparison["at_input_address_count"]
        - comparison["num_input_addresses"]
    ).abs()

    print(
        "Diferencia media input count vs augmented:",
        round(difference.mean(), 6)
    )

if "num_output_addresses" in features.columns:
    comparison = topology.merge(
        features[["txId", "num_output_addresses"]],
        on="txId"
    )

    difference = (
        comparison["at_output_address_count"]
        - comparison["num_output_addresses"]
    ).abs()

    print(
        "Diferencia media output count vs augmented:",
        round(difference.mean(), 6)
    )


# ============================================================
# 5. HISTORIAL PREVIO DE CADA DIRECCION
# ============================================================

section("5. HISTORIAL TEMPORAL DE DIRECCIONES")

# Contamos cuántas veces participó cada dirección
# en cada timestep, separando entradas y salidas.

address_step = (
    participants
    .groupby(["address", "Time step", "role"])
    .size()
    .unstack(fill_value=0)
    .reset_index()
)

for role in ["input", "output"]:
    if role not in address_step.columns:
        address_step[role] = 0

address_step = address_step.rename(
    columns={
        "input": "current_input_count",
        "output": "current_output_count"
    }
)

address_step = address_step.sort_values(
    ["address", "Time step"]
).reset_index(drop=True)

# Acumulado hasta el timestep actual menos la actividad
# del propio timestep = actividad estrictamente anterior.
address_step["prior_input_count"] = (
    address_step.groupby("address")["current_input_count"]
    .cumsum()
    - address_step["current_input_count"]
)

address_step["prior_output_count"] = (
    address_step.groupby("address")["current_output_count"]
    .cumsum()
    - address_step["current_output_count"]
)

address_step["prior_total_count"] = (
    address_step["prior_input_count"]
    + address_step["prior_output_count"]
)

history_columns = [
    "prior_input_count",
    "prior_output_count",
    "prior_total_count"
]

history = address_step[
    ["address", "Time step"] + history_columns
].copy()

# Consultar el historial de cada dirección participante
# en cada transacción.
# El historial de timestep t excluye TODA actividad del
# mismo timestep: sólo contiene timesteps anteriores.

queries = participants[
    ["txId", "address", "role", "Time step"]
].copy()

queries = queries.sort_values(
    ["Time step", "address"]
).reset_index(drop=True)

history = history.sort_values(
    ["Time step", "address"]
).reset_index(drop=True)

queries_with_history = pd.merge_asof(
    queries,
    history,
    on="Time step",
    by="address",
    direction="backward",
    allow_exact_matches=True
)

queries_with_history[history_columns] = (
    queries_with_history[history_columns].fillna(0)
)

print(
    "Participaciones con historial:",
    len(queries_with_history)
)

print(
    "Direcciones sin actividad en timesteps anteriores:",
    int((queries_with_history["prior_total_count"] == 0).sum())
)


# ============================================================
# 6. AGREGAR HISTORIAL POR TRANSACCION
# ============================================================

section("6. AGREGACION DE HISTORIAL POR TRANSACCION")

graph_parts = []

for role in ["input", "output"]:

    subset = queries_with_history[
        queries_with_history["role"] == role
    ].copy()

    aggregations = {}

    for col in history_columns:
        aggregations[col] = [
            "mean",
            "max",
            "sum",
            "std"
        ]

    aggregated = subset.groupby("txId").agg(
        aggregations
    )

    aggregated.columns = [
        f"at_{role}_{metric}_{stat}"
        for metric, stat in aggregated.columns
    ]

    aggregated = aggregated.reset_index()

    graph_parts.append(aggregated)

graph_features = features[["txId"]].copy()

for part in graph_parts:
    graph_features = graph_features.merge(
        part,
        on="txId",
        how="left"
    )

# Incorporar características topológicas.
graph_features = graph_features.merge(
    topology,
    on="txId",
    how="left"
)

graph_columns = [
    c for c in graph_features.columns if c != "txId"
]

# Guardar tabla completa.
graph_features.to_csv(
    OUT / "address_transaction_features.csv",
    index=False
)

print("Características Address-Transaction:", len(graph_columns))

print("\nPrimeras características:")
print(graph_columns[:15])

print(
    "\nTransacciones con información de grafo:",
    int(graph_features[graph_columns].notna().any(axis=1).sum())
)


# ============================================================
# 7. DATASET SUPERVISADO
# ============================================================

section("7. DATASET SUPERVISADO")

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

# Excluir clase desconocida.
df = df[df["class"].isin([1, 2])].copy()

df["target"] = (df["class"] == 1).astype(int)

print("Dataset:", df.shape)
print("Ilícitas:", int(df["target"].sum()))
print("Lícitas:", int((df["target"] == 0).sum()))

# Las cuatro variables de conteo ya existen conceptualmente
# en las augmented originales. No las duplicamos en el modelo.
# Las conservamos en el CSV de auditoría.

duplicated_topology = [
    "at_input_address_count",
    "at_input_unique_addresses",
    "at_output_address_count",
    "at_output_unique_addresses",
    "at_input_output_ratio"
]

graph_model_columns = [
    c for c in graph_columns
    if c not in duplicated_topology
]

experiments = {
    "A_ORIGINAL_182": original_features,
    "B_ORIGINAL_PLUS_ADDRTX": (
        original_features + graph_model_columns
    )
}

print("\nExperimentos:")

for name, cols in experiments.items():
    print(name, "->", len(cols), "características")


# ============================================================
# 8. PARTICIONES TEMPORALES
# ============================================================

section("8. PARTICIONES TEMPORALES")

train = df[df["Time step"] <= 30].copy()

validation = df[
    (df["Time step"] >= 31)
    & (df["Time step"] <= 34)
].copy()

test = df[df["Time step"] >= 35].copy()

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
# 9. MODELOS Y METRICAS
# ============================================================

def create_models(y):

    positives = int(y.sum())
    negatives = int((y == 0).sum())

    weight = negatives / max(positives, 1)

    return {
        "RandomForest": RandomForestClassifier(
            n_estimators=400,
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
            scale_pos_weight=weight,
            verbosity=-1,
            n_jobs=-1,
            random_state=RANDOM_STATE
        )
    }


def select_threshold(y, probabilities):

    precision, recall, thresholds = precision_recall_curve(
        y, probabilities
    )

    if len(thresholds) == 0:
        return 0.5

    p = precision[:-1]
    r = recall[:-1]

    f1 = 2 * p * r / (p + r + 1e-12)

    return float(thresholds[np.argmax(f1)])


def calculate_metrics(y, probabilities, threshold):

    predictions = (
        probabilities >= threshold
    ).astype(int)

    return {
        "AP": average_precision_score(y, probabilities),
        "ROC_AUC": roc_auc_score(y, probabilities),
        "Precision": precision_score(
            y, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y, predictions, zero_division=0
        ),
        "F1": f1_score(
            y, predictions, zero_division=0
        ),
        "threshold": threshold
    }


# ============================================================
# 10. ENTRENAMIENTO
# ============================================================

section("9. ENTRENAMIENTO Y COMPARACION")

results = []
predictions_list = []
models_saved = {}

y_train = train["target"].to_numpy()
y_val = validation["target"].to_numpy()
y_test = test["target"].to_numpy()

for experiment_name, columns in experiments.items():

    print("\n" + "#" * 65)
    print(experiment_name)
    print("Características:", len(columns))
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

    # Sólo conservar columnas que tengan algún dato en TRAIN.
    usable = X_train.columns[
        X_train.notna().any()
    ].tolist()

    X_train = X_train[usable]
    X_val = X_val[usable]
    X_test = X_test[usable]

    print("Características utilizables:", len(usable))

    for model_name, model in create_models(y_train).items():

        print(f"\nEntrenando {model_name}...")

        # La imputación se ajusta exclusivamente con TRAIN.
        pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", model)
        ])

        pipeline.fit(X_train, y_train)

        val_prob = pipeline.predict_proba(X_val)[:, 1]
        threshold = select_threshold(y_val, val_prob)

        test_prob = pipeline.predict_proba(X_test)[:, 1]

        metrics = calculate_metrics(
            y_test, test_prob, threshold
        )

        row = {
            "experiment": experiment_name,
            "model": model_name,
            "n_features": len(usable),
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

        model_key = f"{experiment_name}_{model_name}"
        models_saved[model_key] = pipeline

        pred = pd.DataFrame({
            "txId": test["txId"].to_numpy(),
            "Time step": test["Time step"].to_numpy(),
            "y_true": y_test,
            "probability_illicit": test_prob,
            "prediction": (test_prob >= threshold).astype(int),
            "experiment": experiment_name,
            "model": model_name
        })

        predictions_list.append(pred)

        fitted_model = pipeline.named_steps["model"]

        if hasattr(fitted_model, "feature_importances_"):

            importance = pd.DataFrame({
                "feature": usable,
                "importance": fitted_model.feature_importances_
            }).sort_values(
                "importance", ascending=False
            )

            importance.to_csv(
                OUT / f"importance_{model_key}.csv",
                index=False
            )


# ============================================================
# 11. RESULTADOS
# ============================================================

section("10. RESULTADOS FINALES")

results_df = pd.DataFrame(results).sort_values(
    "AP", ascending=False
)

print(results_df.to_string(index=False))

results_df.to_csv(
    OUT / "results_comparison.csv",
    index=False
)

predictions_df = pd.concat(
    predictions_list,
    ignore_index=True
)

predictions_df.to_csv(
    OUT / "test_predictions.csv",
    index=False
)

best = results_df.iloc[0]

best_key = f"{best['experiment']}_{best['model']}"

joblib.dump(
    models_saved[best_key],
    OUT / "best_address_transaction_model.joblib"
)

summary = {
    "best_experiment": str(best["experiment"]),
    "best_model": str(best["model"]),
    "n_features": int(best["n_features"]),
    "AP": float(best["AP"]),
    "ROC_AUC": float(best["ROC_AUC"]),
    "Precision": float(best["Precision"]),
    "Recall": float(best["Recall"]),
    "F1": float(best["F1"]),
    "threshold": float(best["threshold"]),
    "graph_features": graph_model_columns,
    "temporal_history": "Strictly earlier timesteps only"
}

with open(
    OUT / "experiment_summary.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(summary, f, indent=4, ensure_ascii=False)

section("EXPERIMENTO FINALIZADO")

print("Resultados:", OUT)
print("Mejor experimento:", best_key)
print("AP:", round(best["AP"], 4))
print("ROC-AUC:", round(best["ROC_AUC"], 4))
print("F1:", round(best["F1"], 4))
