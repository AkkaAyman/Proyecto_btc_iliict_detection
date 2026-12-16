
# =============================================================================
# ELLIPTIC++ — COMPLETE WALLET CLASSIFICATION EXPERIMENTS
# =============================================================================
# Objetivo:
#   Comparar familias de características para detectar wallets ilícitas.
#
# Target:
#   class 1 = ilícita (1)
#   class 2 = lícita  (0)
#   class 3 = desconocida (excluida)
#
# Evaluación:
#   Train: first_step <= 30
#   Validation: 31-34
#   Test: 35-49
#
# Validación temporal expanding-window:
#   <=18 -> 19-22
#   <=22 -> 23-26
#   <=26 -> 27-30
#   <=30 -> 31-34
#
# IMPORTANTE:
#   Las features actuales son agregados retrospectivos de vida completa.
#   No representan una predicción temporal libre de leakage.
# =============================================================================

from pathlib import Path
import json
import warnings
import joblib

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    precision_recall_curve,
    confusion_matrix
)
from sklearn.inspection import permutation_importance
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from lightgbm import LGBMClassifier

warnings.filterwarnings("ignore")

# =============================================================================
# 0. CONFIGURACIÓN
# =============================================================================

BASE = Path(__file__).resolve().parent

OUTPUT = BASE / "output" / "entrenamiento_completo"
FIGS = OUTPUT / "figs"
MODELS = OUTPUT / "models"

for folder in [OUTPUT, FIGS, MODELS]:
    folder.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42

# Límites de coste computacional
PERMUTATION_SAMPLE = 20000
PERMUTATION_REPEATS = 2
CORRELATION_SAMPLE = 50000

# Umbral para correlaciones redundantes
CORRELATION_THRESHOLD = 0.90

# Máximo número de features en la selección
TOP_K_MAX = 40

# =============================================================================
# 1. CARGA DE DATOS
# =============================================================================

print("\n" + "=" * 80)
print("1. CARGA DE DATOS")
print("=" * 80)

addresses_path = BASE / "output" / "addresses.parquet"
graph_path = BASE / "output" / "graph_features.parquet"

if not addresses_path.exists():
    raise FileNotFoundError(addresses_path)

if not graph_path.exists():
    raise FileNotFoundError(graph_path)

addresses = pd.read_parquet(addresses_path)
graph = pd.read_parquet(graph_path)

print("Addresses:", addresses.shape)
print("Graph:", graph.shape)

if "address" not in addresses.columns:
    raise ValueError("addresses.parquet no contiene address")

if "address" not in graph.columns:
    raise ValueError("graph_features.parquet no contiene address")

# Evitar duplicados de columnas al unir
graph_columns = [
    c for c in graph.columns
    if c == "address" or c not in addresses.columns
]

df = addresses.merge(
    graph[graph_columns],
    on="address",
    how="left",
    validate="one_to_one"
)

print("Dataset unido:", df.shape)

# =============================================================================
# 2. VALIDACIÓN DE COLUMNAS FUNDAMENTALES
# =============================================================================

required = ["address", "class", "first_step"]

missing = [c for c in required if c not in df.columns]

if missing:
    raise ValueError(f"Faltan columnas fundamentales: {missing}")

df["class"] = pd.to_numeric(df["class"], errors="coerce")
df["first_step"] = pd.to_numeric(df["first_step"], errors="coerce")

df = df[df["class"].isin([1, 2])].copy()
df = df.dropna(subset=["first_step"]).copy()

df["y"] = (df["class"] == 1).astype(int)

print("\nDataset supervisado:", df.shape)
print("Ilícitas:", int(df["y"].sum()))
print("Lícitas:", int((df["y"] == 0).sum()))
print("Prevalencia:", round(df["y"].mean(), 5))

# =============================================================================
# 3. CONSTRUCCIÓN DE VARIABLES ENGINEERED
# =============================================================================

print("\n" + "=" * 80)
print("3. VARIABLES ENGINEERED")
print("=" * 80)

EPS = 1e-9

def find_col(data, candidates):
    """Encuentra la primera columna existente entre varios alias."""
    for c in candidates:
        if c in data.columns:
            return c
    return None


def get_numeric(data, candidates):
    """Devuelve una serie numérica; si no existe, devuelve NaN."""
    c = find_col(data, candidates)

    if c is None:
        return pd.Series(np.nan, index=data.index)

    return pd.to_numeric(data[c], errors="coerce")


def safe_div(a, b):
    """División segura."""
    return a / (b.abs() + EPS)


eng = pd.DataFrame(index=df.index)

total_txs = get_numeric(df, ["total_txs"])
sender_txs = get_numeric(
    df,
    ["num_txs_as_sender", "num_txs_as_sender_total"]
)
receiver_txs = get_numeric(
    df,
    ["num_txs_as_receiver", "num_txs_as_receiver_total",
     "num_txs_as receiver"]
)

btc_total = get_numeric(df, ["btc_transacted_total"])
btc_received = get_numeric(df, ["btc_received_total"])
btc_sent = get_numeric(df, ["btc_sent_total"])

fees_total = get_numeric(df, ["fees_total"])
fees_mean = get_numeric(df, ["fees_mean"])

timesteps = get_numeric(
    df,
    ["num_timesteps_appeared_in"]
)

lifetime = get_numeric(df, ["lifetime_in_blocks"])

btc_received_max = get_numeric(df, ["btc_received_max"])
btc_sent_max = get_numeric(df, ["btc_sent_max"])

partners = get_numeric(
    df,
    ["transacted_w_address_total"]
)

repeat_partners = get_numeric(
    df,
    ["num_addr_transacted_multiple"]
)

btc_received_min = get_numeric(df, ["btc_received_min"])

# 1. Proporción de transacciones como emisor
eng["eng_sender_share"] = safe_div(
    sender_txs,
    total_txs
)

# 2. BTC medio por transacción
eng["eng_btc_per_tx"] = safe_div(
    btc_total,
    total_txs
)

# 3. Comisiones por transacción
eng["eng_fees_per_tx"] = safe_div(
    fees_total,
    total_txs
)

# 4. Transacciones por timestep
eng["eng_txs_per_step"] = safe_div(
    total_txs,
    timesteps
)

# 5. Duración por transacción
eng["eng_lifetime_per_tx"] = safe_div(
    lifetime,
    total_txs
)

# 6. Ratio de BTC recibido frente a enviado
eng["eng_balance_ratio"] = safe_div(
    btc_received,
    btc_sent
)

# 7. Concentración de recepción
eng["eng_recv_concentration"] = safe_div(
    btc_received_max,
    btc_received
)

# 8. Concentración de envío
eng["eng_sent_concentration"] = safe_div(
    btc_sent_max,
    btc_sent
)

# 9. Comisiones relativas al volumen
eng["eng_fee_to_amount"] = safe_div(
    fees_total,
    btc_total
)

# 10. Partners por transacción
eng["eng_partners_per_tx"] = safe_div(
    partners,
    total_txs
)

# 11. Proporción de partners repetidos
eng["eng_repeat_partner_share"] = safe_div(
    repeat_partners,
    partners
)

# 12. Dispersión del volumen recibido (máximo/mínimo)
eng["eng_recv_spread"] = safe_div(
    btc_received_max,
    btc_received_min
)

# 13. Wallet que solo recibe
eng["eng_recv_only"] = (
    (sender_txs.fillna(0) == 0) &
    (receiver_txs.fillna(0) > 0)
).astype(float)

# 14. Wallet con una única transacción
eng["eng_single_tx"] = (
    total_txs == 1
).astype(float)

# Evitar infinitos
eng = eng.replace([np.inf, -np.inf], np.nan)

# Eliminar columnas completamente vacías
eng = eng.dropna(axis=1, how="all")

# Incorporar engineered al dataset ANTES de crear particiones
df = df.drop(
    columns=[c for c in eng.columns if c in df.columns]
)

df = pd.concat([df, eng], axis=1)

print("Variables engineered disponibles:", len(eng.columns))

for c in eng.columns:
    print(
        f"{c:35s}",
        "no nulos:",
        int(df[c].notna().sum())
    )

# =============================================================================
# 4. PARTICIONES PRINCIPALES
# =============================================================================

print("\n" + "=" * 80)
print("4. PARTICIONES")
print("=" * 80)

train = df[df["first_step"] <= 30].copy()

val = df[
    (df["first_step"] >= 31) &
    (df["first_step"] <= 34)
].copy()

test = df[df["first_step"] >= 35].copy()

for name, data in [
    ("TRAIN", train),
    ("VALIDATION", val),
    ("TEST", test)
]:
    print(
        name,
        data.shape,
        "| ilícitas:", int(data["y"].sum()),
        "| lícitas:", int((data["y"] == 0).sum()),
        "| prevalencia:", round(data["y"].mean(), 5)
    )

# =============================================================================
# 5. IDENTIFICACIÓN DE FAMILIAS
# =============================================================================

print("\n" + "=" * 80)
print("5. FAMILIAS DE CARACTERÍSTICAS")
print("=" * 80)

META = {
    "address",
    "class",
    "y",
    "first_step",
    "last_step",
    "n_steps",
    "n_feature_rows",
    "node_id",
    "split",
    "top_hub"
}

TIME_LEAK = {
    "first_block_appeared_in",
    "last_block_appeared_in",
    "first_sent_block",
    "first_received_block"
}

GRAPH_COLS = [
    c for c in df.columns
    if c.startswith("g_")
]

NEIGHBOR_COLS = [
    c for c in GRAPH_COLS
    if c.startswith("g_nb_")
]

GRAPH_STRUCTURE_COLS = [
    c for c in GRAPH_COLS
    if c not in NEIGHBOR_COLS
]

ENG_COLS = [
    c for c in eng.columns
    if c in df.columns
]

RAW_COLS = [
    c for c in df.columns
    if c not in META
    and c not in TIME_LEAK
    and c not in GRAPH_COLS
    and c not in ENG_COLS
    and pd.api.types.is_numeric_dtype(df[c])
]

TEMPORAL_TOKENS = [
    "lifetime",
    "timesteps",
    "blocks_btwn",
    "txs_per_step"
]

TEMPORAL_COLS = [
    c for c in RAW_COLS + ENG_COLS
    if any(token in c.lower() for token in TEMPORAL_TOKENS)
]

ACTIVITY_COLS = [
    c for c in RAW_COLS
    if c not in TEMPORAL_COLS
]

FAMILIES = {
    "01_ACTIVITY": ACTIVITY_COLS,
    "02_TEMPORAL": TEMPORAL_COLS,
    "03_GRAPH_STRUCTURE": GRAPH_STRUCTURE_COLS,
    "04_GRAPH_NEIGHBORS": NEIGHBOR_COLS,
    "05_ENGINEERED": ENG_COLS,
    "06_RAW_ENGINEERED": RAW_COLS + ENG_COLS,
    "07_GRAPH": GRAPH_COLS,
    "08_ALL": RAW_COLS + ENG_COLS + GRAPH_COLS
}


def valid_features(features, data):
    result = []

    for c in dict.fromkeys(features):

        if c not in data.columns:
            print("[AVISO] No existe:", c)
            continue

        if not pd.api.types.is_numeric_dtype(data[c]):
            continue

        if data[c].notna().sum() == 0:
            continue

        if data[c].nunique(dropna=True) <= 1:
            continue

        result.append(c)

    return result


for name in FAMILIES:
    FAMILIES[name] = valid_features(
        FAMILIES[name],
        train
    )

    print(f"{name}: {len(FAMILIES[name])} variables")

    if FAMILIES[name]:
        print("  ", FAMILIES[name])

# =============================================================================
# 6. CORTES TEMPORALES EXPANDING WINDOW
# =============================================================================

FOLDS = [
    (18, 19, 22),
    (22, 23, 26),
    (26, 27, 30),
    (30, 31, 34)
]


def get_folds(data):
    folds = []

    for train_end, val_start, val_end in FOLDS:

        tr = data[data["first_step"] <= train_end]

        va = data[
            (data["first_step"] >= val_start) &
            (data["first_step"] <= val_end)
        ]

        if len(tr) == 0 or len(va) == 0:
            continue

        if tr["y"].nunique() < 2 or va["y"].nunique() < 2:
            continue

        folds.append((tr, va))

    return folds


folds = get_folds(df)

print("\nCortes disponibles:", len(folds))

# =============================================================================
# 7. MODELO LIGHTGBM
# =============================================================================

def make_lgbm():
    return LGBMClassifier(
        objective="binary",
        n_estimators=600,
        learning_rate=0.02,
        num_leaves=63,
        max_depth=-1,
        min_child_samples=100,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbosity=-1
    )


def prepare_xy(data, features):
    X = data[features].copy()

    X = X.replace(
        [np.inf, -np.inf],
        np.nan
    )

    y = data["y"].astype(int)

    return X, y


def evaluate_lgbm_cv(features, folds):
    results = []

    if not features:
        return pd.DataFrame()

    for fold_number, (tr, va) in enumerate(folds, 1):

        X_train, y_train = prepare_xy(tr, features)
        X_val, y_val = prepare_xy(va, features)

        model = make_lgbm()

        model.fit(X_train, y_train)

        probabilities = model.predict_proba(X_val)[:, 1]

        ap = average_precision_score(
            y_val,
            probabilities
        )

        auc = roc_auc_score(
            y_val,
            probabilities
        )

        results.append({
            "fold": fold_number,
            "AP": ap,
            "ROC_AUC": auc,
            "n_features": len(features)
        })

        print(
            f"    Fold {fold_number}: "
            f"AP={ap:.4f} | AUC={auc:.4f}"
        )

    return pd.DataFrame(results)


# =============================================================================
# 8. EXPERIMENTOS POR FAMILIA
# =============================================================================

print("\n" + "=" * 80)
print("8. EXPERIMENTOS POR FAMILIA")
print("=" * 80)

family_results = []

for family_name, features in FAMILIES.items():

    if len(features) == 0:
        print(f"\n{family_name}: SIN VARIABLES")
        continue

    print(f"\nExperimento: {family_name}")
    print("Variables:", len(features))

    result = evaluate_lgbm_cv(
        features,
        folds
    )

    if result.empty:
        continue

    family_results.append({
        "family": family_name,
        "n_features": len(features),
        "AP_mean": result["AP"].mean(),
        "AP_std": result["AP"].std(),
        "AUC_mean": result["ROC_AUC"].mean()
    })

    result.to_csv(
        OUTPUT / f"cv_{family_name}.csv",
        index=False
    )

family_df = pd.DataFrame(family_results)

family_df.to_csv(
    OUTPUT / "family_comparison.csv",
    index=False
)

print("\nCOMPARACIÓN DE FAMILIAS")
print(family_df.to_string(index=False))

# =============================================================================
# 9. GRÁFICA COMPARACIÓN DE FAMILIAS
# =============================================================================

if not family_df.empty:

    plt.figure(figsize=(13, 7))

    sns.barplot(
        data=family_df,
        x="family",
        y="AP_mean"
    )

    plt.xticks(rotation=40, ha="right")
    plt.ylabel("Average Precision")
    plt.xlabel("Familia")
    plt.title("Comparación de familias de características")
    plt.tight_layout()

    plt.savefig(
        FIGS / "01_family_comparison.png",
        dpi=180
    )

    plt.close()

# =============================================================================
# 10. PERMUTATION IMPORTANCE
# =============================================================================

print("\n" + "=" * 80)
print("10. PERMUTATION IMPORTANCE")
print("=" * 80)

ALL_FEATURES = FAMILIES["08_ALL"]

if len(ALL_FEATURES) == 0:
    raise ValueError("No hay features para permutation importance")

importance_values = []

# Utilizamos los tres primeros cortes para seleccionar.
for fold_number, (tr, va) in enumerate(folds[:3], 1):

    print(f"\nPermutation importance — fold {fold_number}")

    X_train, y_train = prepare_xy(tr, ALL_FEATURES)
    X_val, y_val = prepare_xy(va, ALL_FEATURES)

    model = make_lgbm()
    model.fit(X_train, y_train)

    # Muestreo de evaluación para controlar coste
    if len(X_val) > PERMUTATION_SAMPLE:

        rng = np.random.default_rng(
            RANDOM_STATE + fold_number
        )

        indices = rng.choice(
            len(X_val),
            PERMUTATION_SAMPLE,
            replace=False
        )

        X_sample = X_val.iloc[indices]
        y_sample = y_val.iloc[indices]

    else:
        X_sample = X_val
        y_sample = y_val

    perm = permutation_importance(
        model,
        X_sample,
        y_sample,
        scoring="average_precision",
        n_repeats=PERMUTATION_REPEATS,
        random_state=RANDOM_STATE,
        n_jobs=2
    )

    for feature, mean, std in zip(
        ALL_FEATURES,
        perm.importances_mean,
        perm.importances_std
    ):

        importance_values.append({
            "fold": fold_number,
            "feature": feature,
            "importance": mean,
            "importance_std": std
        })


importance_df = pd.DataFrame(importance_values)

importance_summary = (
    importance_df
    .groupby("feature")
    .agg(
        importance_mean=("importance", "mean"),
        importance_std=("importance", "std")
    )
    .sort_values("importance_mean", ascending=False)
    .reset_index()
)

importance_summary.to_csv(
    OUTPUT / "permutation_importance.csv",
    index=False
)

print("\nTOP 30 FEATURES")
print(importance_summary.head(30).to_string(index=False))

# =============================================================================
# 11. GRÁFICA IMPORTANCIA
# =============================================================================

top_importance = importance_summary.head(30).sort_values(
    "importance_mean"
)

plt.figure(figsize=(12, 10))

plt.barh(
    top_importance["feature"],
    top_importance["importance_mean"]
)

plt.xlabel("Permutation importance (AP)")
plt.title("Top 30 variables — Permutation Importance")
plt.tight_layout()

plt.savefig(
    FIGS / "02_permutation_importance.png",
    dpi=180
)

plt.close()

# =============================================================================
# 12. CORRELACIÓN SPEARMAN Y REDUNDANCIA
# =============================================================================

print("\n" + "=" * 80)
print("12. CORRELACIÓN Y REDUNDANCIA")
print("=" * 80)

X_corr = train[ALL_FEATURES].copy()

if len(X_corr) > CORRELATION_SAMPLE:

    X_corr = X_corr.sample(
        CORRELATION_SAMPLE,
        random_state=RANDOM_STATE
    )

X_corr = X_corr.replace(
    [np.inf, -np.inf],
    np.nan
)

# Imputación solo para poder calcular correlaciones
X_corr = X_corr.fillna(
    X_corr.median()
)

corr = X_corr.corr(
    method="spearman"
).fillna(0)

corr.to_csv(
    OUTPUT / "spearman_correlation.csv"
)

plt.figure(figsize=(20, 17))

sns.heatmap(
    corr,
    cmap="coolwarm",
    center=0,
    vmin=-1,
    vmax=1,
    xticklabels=True,
    yticklabels=True
)

plt.title("Spearman correlation — All features")
plt.tight_layout()

plt.savefig(
    FIGS / "03_spearman_heatmap.png",
    dpi=180
)

plt.close()

# Clustering jerárquico por |rho|
# Matriz de distancias basada en correlación absoluta
distance = (1 - corr.abs()).copy()

# Crear una copia NumPy modificable
distance_array = distance.to_numpy(
    dtype=np.float64,
    copy=True
)

# Diagonal a cero
np.fill_diagonal(distance_array, 0.0)

# Reconstruir DataFrame
distance = pd.DataFrame(
    distance_array,
    index=corr.index,
    columns=corr.columns
)


if len(ALL_FEATURES) > 1:

    condensed = squareform(
        distance.values,
        checks=False
    )

    Z = linkage(
        condensed,
        method="average"
    )

    cluster_ids = fcluster(
        Z,
        t=1 - CORRELATION_THRESHOLD,
        criterion="distance"
    )

    clusters = pd.DataFrame({
        "feature": ALL_FEATURES,
        "cluster": cluster_ids
    })

else:

    clusters = pd.DataFrame({
        "feature": ALL_FEATURES,
        "cluster": [1]
    })

# Elegir representante con mayor importancia por grupo
importance_map = dict(
    zip(
        importance_summary["feature"],
        importance_summary["importance_mean"]
    )
)

selected_corr = []

for cluster_id, group in clusters.groupby("cluster"):

    candidates = group["feature"].tolist()

    best = max(
        candidates,
        key=lambda c: importance_map.get(c, -np.inf)
    )

    selected_corr.append(best)

clusters.to_csv(
    OUTPUT / "correlation_clusters.csv",
    index=False
)

print("Features originales:", len(ALL_FEATURES))
print("Grupos correlacionados:", clusters["cluster"].nunique())
print("Representantes:", len(selected_corr))

# =============================================================================
# 13. ELIMINACIÓN DE IMPORTANCIA NO POSITIVA
# =============================================================================

positive_features = [
    f for f in selected_corr
    if importance_map.get(f, 0) > 0
]

# Si no hubiera ninguna, conservar al menos las mejor valoradas
if len(positive_features) == 0:
    positive_features = (
        importance_summary["feature"].head(10).tolist()
    )

positive_features = sorted(
    positive_features,
    key=lambda f: importance_map.get(f, 0),
    reverse=True
)

print("\nFeatures tras correlación e importancia:")
print(len(positive_features))
print(positive_features)

# =============================================================================
# 14. SELECCIÓN TOP-K MEDIANTE VALIDACIÓN TEMPORAL
# =============================================================================

print("\n" + "=" * 80)
print("14. TOP-K FEATURE SELECTION")
print("=" * 80)

topk_results = []

max_k = min(
    TOP_K_MAX,
    len(positive_features)
)

for k in range(1, max_k + 1):

    selected_k = positive_features[:k]

    result = evaluate_lgbm_cv(
        selected_k,
        folds
    )

    if result.empty:
        continue

    topk_results.append({
        "k": k,
        "AP_mean": result["AP"].mean(),
        "AP_std": result["AP"].std(),
        "AUC_mean": result["ROC_AUC"].mean()
    })

topk_df = pd.DataFrame(topk_results)

topk_df.to_csv(
    OUTPUT / "topk_comparison.csv",
    index=False
)

if topk_df.empty:
    raise ValueError("No se pudieron evaluar los modelos top-k")

best_ap = topk_df["AP_mean"].max()

# Regla: menor k a menos de 0.005 del máximo
eligible = topk_df[
    topk_df["AP_mean"] >= best_ap - 0.005
]

best_k = int(eligible.iloc[0]["k"])

SELECTED_FEATURES = positive_features[:best_k]

print("\nMejor K:", best_k)
print("AP CV:", best_ap)
print("Features seleccionadas:")
print(SELECTED_FEATURES)

# =============================================================================
# 15. GRÁFICA AP FRENTE A K
# =============================================================================

plt.figure(figsize=(10, 6))

plt.plot(
    topk_df["k"],
    topk_df["AP_mean"],
    marker="o"
)

plt.axvline(
    best_k,
    linestyle="--",
    label=f"K seleccionado = {best_k}"
)

plt.xlabel("Número de características")
plt.ylabel("Average Precision")
plt.title("Selección de características — AP vs K")
plt.legend()
plt.grid(alpha=0.25)
plt.tight_layout()

plt.savefig(
    FIGS / "04_topk_ap.png",
    dpi=180
)

plt.close()

# =============================================================================
# 16. COMPARACIÓN DE MODELOS
# =============================================================================

print("\n" + "=" * 80)
print("16. COMPARACIÓN DE MODELOS")
print("=" * 80)

MODEL_FEATURE_SETS = {
    "RAW": FAMILIES["01_ACTIVITY"],
    "ENGINEERED": FAMILIES["05_ENGINEERED"],
    "RAW_ENGINEERED": FAMILIES["06_RAW_ENGINEERED"],
    "GRAPH_STRUCTURE": FAMILIES["03_GRAPH_STRUCTURE"],
    "GRAPH_NEIGHBORS": FAMILIES["04_GRAPH_NEIGHBORS"],
    "ALL_GRAPH": FAMILIES["07_GRAPH"],
    "ALL": FAMILIES["08_ALL"],
    "SELECTED": SELECTED_FEATURES
}

def make_rf():
    return RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        min_samples_leaf=3,
        class_weight="balanced_subsample",
        random_state=RANDOM_STATE,
        n_jobs=-1
    )


def make_lr():
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(
            max_iter=1500,
            class_weight="balanced",
            random_state=RANDOM_STATE
        ))
    ])


MODELS = {
    "LightGBM": make_lgbm,
    "RandomForest": make_rf,
    "LogisticRegression": make_lr
}

model_results = []

for set_name, features in MODEL_FEATURE_SETS.items():

    if not features:
        continue

    for model_name, model_factory in MODELS.items():

        print(f"\n{set_name} — {model_name}")

        for fold_number, (tr, va) in enumerate(folds, 1):

            X_train, y_train = prepare_xy(tr, features)
            X_val, y_val = prepare_xy(va, features)

            model = model_factory()

            model.fit(X_train, y_train)

            probabilities = model.predict_proba(X_val)[:, 1]

            model_results.append({
                "feature_set": set_name,
                "model": model_name,
                "fold": fold_number,
                "AP": average_precision_score(
                    y_val,
                    probabilities
                ),
                "ROC_AUC": roc_auc_score(
                    y_val,
                    probabilities
                ),
                "n_features": len(features)
            })

model_results_df = pd.DataFrame(model_results)

model_results_df.to_csv(
    OUTPUT / "model_comparison_cv.csv",
    index=False
)

model_summary = (
    model_results_df
    .groupby(["feature_set", "model"])
    .agg(
        AP_mean=("AP", "mean"),
        AP_std=("AP", "std"),
        AUC_mean=("ROC_AUC", "mean"),
        n_features=("n_features", "first")
    )
    .reset_index()
    .sort_values("AP_mean", ascending=False)
)

model_summary.to_csv(
    OUTPUT / "model_comparison_summary.csv",
    index=False
)

print("\nRESUMEN DE MODELOS")
print(model_summary.to_string(index=False))

# =============================================================================
# 17. GRÁFICA DE COMPARACIÓN DE MODELOS
# =============================================================================

plt.figure(figsize=(14, 7))

sns.barplot(
    data=model_summary,
    x="feature_set",
    y="AP_mean",
    hue="model"
)

plt.xticks(rotation=35, ha="right")
plt.ylabel("Average Precision")
plt.title("Comparación de modelos y familias")
plt.tight_layout()

plt.savefig(
    FIGS / "05_model_comparison.png",
    dpi=180
)

plt.close()

# =============================================================================
# 18. MODELO DEFINITIVO Y VALIDACIÓN
# =============================================================================

print("\n" + "=" * 80)
print("18. MODELO DEFINITIVO")
print("=" * 80)

# Seleccionar la mejor combinación por AP de CV
best_row = model_summary.iloc[0]

best_set = best_row["feature_set"]
best_model_name = best_row["model"]

best_features = MODEL_FEATURE_SETS[best_set]

print("Mejor familia:", best_set)
print("Mejor modelo:", best_model_name)
print("Features:", len(best_features))

model = MODELS[best_model_name]()

X_train, y_train = prepare_xy(train, best_features)
X_val, y_val = prepare_xy(val, best_features)

model.fit(
    X_train,
    y_train
)

val_prob = model.predict_proba(X_val)[:, 1]

# Umbral de F1 elegido SOLO en validación
precision, recall, thresholds = precision_recall_curve(
    y_val,
    val_prob
)

f1_values = (
    2 * precision[:-1] * recall[:-1] /
    (precision[:-1] + recall[:-1] + 1e-12)
)

best_threshold_index = int(np.argmax(f1_values))
best_threshold = float(thresholds[best_threshold_index])

print("Threshold de validación:", best_threshold)
print("F1 validation:", f1_values[best_threshold_index])

# =============================================================================
# 19. TEST FINAL
# =============================================================================

print("\n" + "=" * 80)
print("19. TEST FINAL")
print("=" * 80)

X_test, y_test = prepare_xy(test, best_features)

test_prob = model.predict_proba(X_test)[:, 1]

test_pred = (
    test_prob >= best_threshold
).astype(int)

test_metrics = {
    "model": best_model_name,
    "feature_set": best_set,
    "n_features": len(best_features),
    "threshold": best_threshold,
    "AP": average_precision_score(y_test, test_prob),
    "ROC_AUC": roc_auc_score(y_test, test_prob),
    "Precision": precision_score(
        y_test,
        test_pred,
        zero_division=0
    ),
    "Recall": recall_score(
        y_test,
        test_pred,
        zero_division=0
    ),
    "F1": f1_score(
        y_test,
        test_pred,
        zero_division=0
    )
}

print("\nMÉTRICAS TEST")

for metric, value in test_metrics.items():
    print(f"{metric}: {value}")

pd.DataFrame([test_metrics]).to_csv(
    OUTPUT / "final_test_metrics.csv",
    index=False
)

# =============================================================================
# 20. MATRIZ DE CONFUSIÓN
# =============================================================================

cm = confusion_matrix(
    y_test,
    test_pred
)

plt.figure(figsize=(7, 6))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Lícita", "Ilícita"],
    yticklabels=["Lícita", "Ilícita"]
)

plt.xlabel("Predicción")
plt.ylabel("Real")
plt.title("Matriz de confusión — Test")
plt.tight_layout()

plt.savefig(
    FIGS / "06_confusion_matrix.png",
    dpi=180
)

plt.close()

# =============================================================================
# 21. CURVA PRECISION-RECALL
# =============================================================================

p_test, r_test, _ = precision_recall_curve(
    y_test,
    test_prob
)

plt.figure(figsize=(8, 6))

plt.plot(
    r_test,
    p_test,
    label=f"AP = {test_metrics['AP']:.4f}"
)

plt.axhline(
    y_test.mean(),
    linestyle="--",
    label="Prevalencia positiva"
)

plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall — Test")
plt.legend()
plt.grid(alpha=0.25)
plt.tight_layout()

plt.savefig(
    FIGS / "07_precision_recall_test.png",
    dpi=180
)

plt.close()

# =============================================================================
# 22. MÉTRICAS POR TIMESTEP
# =============================================================================

print("\n" + "=" * 80)
print("22. MÉTRICAS POR TIMESTEP")
print("=" * 80)

step_results = []

test_eval = test[
    ["first_step", "y"]
].copy()

test_eval["probability"] = test_prob
test_eval["prediction"] = test_pred

for step, group in test_eval.groupby("first_step"):

    if group["y"].nunique() < 2:
        ap = np.nan
        auc = np.nan
    else:
        ap = average_precision_score(
            group["y"],
            group["probability"]
        )

        auc = roc_auc_score(
            group["y"],
            group["probability"]
        )

    step_results.append({
        "first_step": step,
        "n_wallets": len(group),
        "n_illicit": int(group["y"].sum()),
        "AP": ap,
        "ROC_AUC": auc
    })

step_df = pd.DataFrame(step_results)

step_df.to_csv(
    OUTPUT / "metrics_by_timestep.csv",
    index=False
)

plt.figure(figsize=(11, 6))

plt.plot(
    step_df["first_step"],
    step_df["AP"],
    marker="o"
)

plt.xlabel("First timestep")
plt.ylabel("Average Precision")
plt.title("Average Precision por timestep — Test")
plt.grid(alpha=0.25)
plt.tight_layout()

plt.savefig(
    FIGS / "08_ap_by_timestep.png",
    dpi=180
)

plt.close()

# =============================================================================
# 23. ANÁLISIS DE ERRORES
# =============================================================================

error_df = test[
    ["address", "first_step", "class", "y"]
].copy()

error_df["probability"] = test_prob
error_df["prediction"] = test_pred

error_df["error_type"] = np.select(
    [
        (error_df["y"] == 0) & (error_df["prediction"] == 1),
        (error_df["y"] == 1) & (error_df["prediction"] == 0)
    ],
    [
        "False Positive",
        "False Negative"
    ],
    default="Correct"
)

error_df.to_csv(
    OUTPUT / "test_error_analysis.csv",
    index=False
)

print("\nERRORES")
print(
    error_df["error_type"].value_counts()
)

# =============================================================================
# 24. GUARDAR MODELO Y CONFIGURACIÓN
# =============================================================================

MODEL_DIR = Path("output") / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

joblib.dump(
    model,
    MODEL_DIR / "best_model.joblib"
)

print(f"Modelo guardado en: {MODEL_DIR / 'model.joblib'}")


with open(
    OUTPUT / "selected_features.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        best_features,
        f,
        indent=4,
        ensure_ascii=False
    )

configuration = {
    "best_model": best_model_name,
    "best_feature_set": best_set,
    "n_features": len(best_features),
    "threshold": best_threshold,
    "test_metrics": {
        k: float(v) if isinstance(v, (np.floating, np.integer)) else v
        for k, v in test_metrics.items()
    },
    "features": best_features,
    "temporal_evaluation": "Retrospective lifetime aggregates",
    "unsupervised_methods": False
}

with open(
    OUTPUT / "experiment_configuration.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        configuration,
        f,
        indent=4,
        ensure_ascii=False
    )

# =============================================================================
# 25. RESUMEN FINAL
# =============================================================================

print("\n" + "=" * 80)
print("EXPERIMENTOS FINALIZADOS")
print("=" * 80)

print("\nMejor modelo:", best_model_name)
print("Mejor conjunto:", best_set)
print("Número de features:", len(best_features))
print("Threshold:", round(best_threshold, 4))
print("Test AP:", round(test_metrics["AP"], 4))
print("Test ROC-AUC:", round(test_metrics["ROC_AUC"], 4))
print("Test Precision:", round(test_metrics["Precision"], 4))
print("Test Recall:", round(test_metrics["Recall"], 4))
print("Test F1:", round(test_metrics["F1"], 4))

print("\nResultados guardados en:")
print(OUTPUT)

print("\nGráficas guardadas en:")
print(FIGS)

print("\nModelos guardados en:")
print(MODELS)

print("\nFIN")
