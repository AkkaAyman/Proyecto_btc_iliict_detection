import pandas as pd
import numpy as np


from lightgbm import LGBMClassifier
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score
)



addresses = pd.read_parquet("output/addresses.parquet")

print("Wallets:", addresses.shape)
print("Columnas:", addresses.columns.tolist())


df = addresses[addresses["class"].isin([1, 2])].copy()

df["target"] = (df["class"] == 1).astype(int)




train = df[df["first_step"] <= 30].copy()
val = df[
    (df["first_step"] >= 31) &
    (df["first_step"] <= 34)
].copy()
test = df[df["first_step"] >= 35].copy()




print("\nPARTICIONES")
for name, data in [
    ("TRAIN", train),
    ("VALIDATION", val),
    ("TEST", test)
]:
    print(
        name,
        data.shape,
        "| ilícitas:", data["target"].sum(),
        "| lícitas:", (data["target"] == 0).sum()
    )




excluded = {
    "address", "class", "target",
    "first_step", "last_step",
    "n_steps", "n_feature_rows",
    "Time step",
    "first_block_appeared_in",
    "last_block_appeared_in",
    "first_sent_block",
    "first_received_block"
}

raw_cols = [
    c for c in df.columns
    if c not in excluded
    and not c.startswith("g_")
    and pd.api.types.is_numeric_dtype(df[c])
]




# ============================================================
# 5. VARIABLES ENGINEERED
# ============================================================

def safe_div(a, b):
    return a / b.replace(0, np.nan)

eng = pd.DataFrame(index=df.index)

# Actividad
if {"num_txs_as_sender", "num_txs_as receiver"}.issubset(df.columns):
    eng["eng_sender_share"] = safe_div(
        df["num_txs_as_sender"],
        df["num_txs_as_sender"] + df["num_txs_as receiver"]
    )

if {"btc_transacted_total", "total_txs"}.issubset(df.columns):
    eng["eng_btc_per_tx"] = safe_div(
        df["btc_transacted_total"], df["total_txs"]
    )

if {"fees_total", "total_txs"}.issubset(df.columns):
    eng["eng_fees_per_tx"] = safe_div(
        df["fees_total"], df["total_txs"]
    )

if {"total_txs", "num_timesteps_appeared_in"}.issubset(df.columns):
    eng["eng_txs_per_step"] = safe_div(
        df["total_txs"], df["num_timesteps_appeared_in"]
    )

if {"lifetime_in_blocks", "total_txs"}.issubset(df.columns):
    eng["eng_lifetime_per_tx"] = safe_div(
        df["lifetime_in_blocks"], df["total_txs"]
    )

if {"btc_sent_total", "btc_received_total"}.issubset(df.columns):
    eng["eng_balance_ratio"] = safe_div(
        df["btc_sent_total"],
        df["btc_sent_total"] + df["btc_received_total"]
    )

# Concentración de importes
if {"btc_received_max", "btc_received_total"}.issubset(df.columns):
    eng["eng_recv_concentration"] = safe_div(
        df["btc_received_max"], df["btc_received_total"]
    )

if {"btc_sent_max", "btc_sent_total"}.issubset(df.columns):
    eng["eng_sent_concentration"] = safe_div(
        df["btc_sent_max"], df["btc_sent_total"]
    )

# Actividad con contrapartes
if {"num_addresses", "total_txs"}.issubset(df.columns):
    eng["eng_partners_per_tx"] = safe_div(
        df["num_addresses"], df["total_txs"]
    )




def make_matrix(data, columns):
    X = data[columns].copy()
    X = X.replace([np.inf, -np.inf], np.nan)
    return X

# Añadimos variables engineered al dataset
for col in eng.columns:
    df[col] = eng[col]

# Recalcular particiones con las variables nuevas
train = df[df["first_step"] <= 30].copy()
val = df[
    (df["first_step"] >= 31) &
    (df["first_step"] <= 34)
].copy()
test = df[df["first_step"] >= 35].copy()

eng_cols = list(eng.columns)

feature_sets = {
    "RAW": raw_cols,
    "ENGINEERED": eng_cols,
    "RAW + ENGINEERED": raw_cols + eng_cols
}

# ============================================================
# 7. ENTRENAMIENTO Y EVALUACIÓN
# ============================================================

def best_f1_threshold(y_true, probabilities):
    thresholds = np.linspace(0.05, 0.95, 181)

    scores = [
        f1_score(
            y_true,
            probabilities >= threshold,
            zero_division=0
        )
        for threshold in thresholds
    ]

    return thresholds[int(np.argmax(scores))]


results = []

for experiment, columns in feature_sets.items():

    print("\n" + "=" * 60)
    print("EXPERIMENTO:", experiment)
    print("Número de variables:", len(columns))

    X_train = make_matrix(train, columns)
    X_val = make_matrix(val, columns)
    X_test = make_matrix(test, columns)

    y_train = train["target"]
    y_val = val["target"]
    y_test = test["target"]

    model = LGBMClassifier(
        n_estimators=400,
        learning_rate=0.05,
        num_leaves=63,
        max_depth=-1,
        min_child_samples=100,
        colsample_bytree=0.8,
        random_state=42,
        verbosity=-1
    )

    model.fit(X_train, y_train)

    p_val = model.predict_proba(X_val)[:, 1]
    p_test = model.predict_proba(X_test)[:, 1]

    threshold = best_f1_threshold(y_val, p_val)

    predictions = (p_test >= threshold).astype(int)

    ap = average_precision_score(y_test, p_test)
    auc = roc_auc_score(y_test, p_test)

    precision = precision_score(
        y_test, predictions, zero_division=0
    )
    recall = recall_score(
        y_test, predictions, zero_division=0
    )
    f1 = f1_score(
        y_test, predictions, zero_division=0
    )

    print("Threshold seleccionado en validation:", round(threshold, 3))
    print("TEST AP:", round(ap, 4))
    print("TEST ROC-AUC:", round(auc, 4))
    print("TEST Precision:", round(precision, 4))
    print("TEST Recall:", round(recall, 4))
    print("TEST F1:", round(f1, 4))

    results.append({
        "experiment": experiment,
        "n_features": len(columns),
        "threshold": threshold,
        "AP": ap,
        "ROC_AUC": auc,
        "Precision": precision,
        "Recall": recall,
        "F1": f1
    })

# ============================================================
# 8. COMPARACIÓN FINAL
# ============================================================

results_df = pd.DataFrame(results)

print("\n\nCOMPARACIÓN DE EXPERIMENTOS")
print(results_df.to_string(index=False))

results_df.to_csv(
    "output/resultados_fase1.csv",
    index=False
)