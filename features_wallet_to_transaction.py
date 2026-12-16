
from pathlib import Path
import numpy as np
import pandas as pd
import json

# ============================================================
# CONFIGURACION
# ============================================================

BASE = Path(__file__).resolve().parent
OUTPUT = BASE / "output"
RESULTS = BASE / "features_wallet_transaction"

RESULTS.mkdir(exist_ok=True, parents=True)

PATH_TX = BASE / "txs_features.csv"
PATH_ADDR_TX = BASE / "AddrTx_edgelist.csv"
PATH_TX_ADDR = BASE / "TxAddr_edgelist.csv"

PATH_ADDRESSES = OUTPUT / "addresses.parquet"
PATH_GRAPH = OUTPUT / "graph_features.parquet"

# ============================================================
# FUNCIONES
# ============================================================

def normalize_id(series):
    return series.astype("string").str.strip()


def find_address_column(df, name):
    candidates = [
        "address",
        "address_id",
        "wallet",
        "wallet_id",
        "addr",
        "input_address",
        "output_address"
    ]

    for col in candidates:
        if col in df.columns:
            return col

    raise ValueError(
        f"No encuentro la columna identificadora de wallet en {name}. "
        f"Columnas disponibles: {list(df.columns)}"
    )


def clean_wallet_features(df):
    """
    Excluimos identificadores y etiquetas.
    Conservamos las variables numéricas de wallet.
    """

    forbidden = {
        "address", "address_id", "wallet", "wallet_id",
        "addr", "class", "label", "target",
        "wallet_class", "is_illicit"
    }

    cols = []

    for col in df.columns:
        name = str(col).lower()

        if name in forbidden:
            continue

        if any(x in name for x in [
            "label", "target", "illicit", "licit", "class"
        ]):
            continue

        if name in {
            "last_step", "n_steps", "n_feature_rows",
            "num_timesteps_appeared_in"
        }:
            continue

        if pd.api.types.is_numeric_dtype(df[col]):
            cols.append(col)

    return df[cols].copy()


def aggregate_wallets(
    relations,
    wallet_features,
    address_col,
    role,
    tx_col="txId"
):
    """
    Agrega características de las wallets participantes
    en cada transacción.

    Calcula:
      - mean
      - max
      - min
      - std
      - sum

    No utiliza etiquetas de wallets.
    """

    print(f"\nAgregando wallets {role}...")

    rel = relations[[tx_col, address_col]].copy()

    rel[tx_col] = normalize_id(rel[tx_col])
    rel[address_col] = normalize_id(rel[address_col])

    merged = rel.merge(
        wallet_features,
        left_on=address_col,
        right_on="address",
        how="left",
        validate="many_to_one"
    )

    feature_cols = [
        c for c in wallet_features.columns
        if c != "address"
    ]

    print("Relaciones:", len(rel))
    print("Relaciones con wallet encontrada:",
          merged[feature_cols].notna().any(axis=1).sum())
    print("Variables wallet:", len(feature_cols))

    aggregations = {
        col: ["mean", "max", "min", "std", "sum"]
        for col in feature_cols
    }

    grouped = merged.groupby(tx_col).agg(aggregations)

    grouped.columns = [
        f"{role}_{feature}_{stat}"
        for feature, stat in grouped.columns
    ]

    grouped = grouped.reset_index()

    count = (
        merged.groupby(tx_col)[address_col]
        .nunique()
        .rename(f"{role}_unique_wallets")
        .reset_index()
    )

    result = grouped.merge(
        count,
        on=tx_col,
        how="left"
    )

    return result


# ============================================================
# 1. CARGAR DATOS
# ============================================================

print("=" * 75)
print("1. CARGA DE DATOS")
print("=" * 75)

tx = pd.read_csv(PATH_TX, low_memory=False)
addr_tx = pd.read_csv(PATH_ADDR_TX)
tx_addr = pd.read_csv(PATH_TX_ADDR)

addresses = pd.read_parquet(PATH_ADDRESSES)
graph = pd.read_parquet(PATH_GRAPH)

print("Transactions:", tx.shape)
print("AddrTx:", addr_tx.shape)
print("TxAddr:", tx_addr.shape)
print("Addresses:", addresses.shape)
print("Graph features:", graph.shape)

# ============================================================
# 2. NORMALIZAR IDENTIFICADORES
# ============================================================

tx["txId"] = normalize_id(tx["txId"])
addr_tx["txId"] = normalize_id(addr_tx["txId"])
tx_addr["txId"] = normalize_id(tx_addr["txId"])

# Identificar clave de wallet.
address_key = find_address_column(addresses, "addresses")
graph_key = find_address_column(graph, "graph_features")

addresses = addresses.copy()
graph = graph.copy()

addresses[address_key] = normalize_id(addresses[address_key])
graph[graph_key] = normalize_id(graph[graph_key])

addresses = addresses.rename(
    columns={address_key: "address"}
)

graph = graph.rename(
    columns={graph_key: "address"}
)

# ============================================================
# 3. UNIFICAR FEATURES DE WALLET Y GRAFO
# ============================================================

print("\n" + "=" * 75)
print("2. UNIFICACION DE CARACTERISTICAS")
print("=" * 75)

# Evitar duplicados de columnas.
graph_features = [
    c for c in graph.columns
    if c != "address" and c not in addresses.columns
]

wallet = addresses.merge(
    graph[["address"] + graph_features],
    on="address",
    how="left",
    validate="one_to_one"
)

wallet["address"] = normalize_id(wallet["address"])

wallet_features = clean_wallet_features(wallet)

wallet_features.insert(
    0, "address", wallet["address"].values
)

print("Wallets:", len(wallet_features))
print("Features numéricas:", len(wallet_features.columns) - 1)

# ============================================================
# 4. AGREGAR INPUT WALLETS
# ============================================================

print("\n" + "=" * 75)
print("3. INPUT WALLETS")
print("=" * 75)

input_features = aggregate_wallets(
    relations=addr_tx,
    wallet_features=wallet_features,
    address_col="input_address",
    role="input"
)

# ============================================================
# 5. AGREGAR OUTPUT WALLETS
# ============================================================

print("\n" + "=" * 75)
print("4. OUTPUT WALLETS")
print("=" * 75)

output_features = aggregate_wallets(
    relations=tx_addr,
    wallet_features=wallet_features,
    address_col="output_address",
    role="output"
)

# ============================================================
# 6. UNIR INPUTS Y OUTPUTS
# ============================================================

print("\n" + "=" * 75)
print("5. UNIFICACION POR TRANSACCION")
print("=" * 75)

combined = input_features.merge(
    output_features,
    on="txId",
    how="outer"
)

# Número de wallets y variables ausentes.
# Conservar TODAS las transacciones originales.
# Las 965 transacciones sin relaciones tendrán NaN
# en las características derivadas de wallets.

combined = tx[["txId", "Time step"]].copy()

combined["txId"] = normalize_id(combined["txId"])

combined = combined.merge(
    input_features,
    on="txId",
    how="left",
    validate="one_to_one"
)

combined = combined.merge(
    output_features,
    on="txId",
    how="left",
    validate="one_to_one"
)

combined = combined.replace([np.inf, -np.inf], np.nan)

print("Transacciones originales:", len(tx))
print("Transacciones conservadas:", len(combined))
print("Sin features de inputs:",
      combined.filter(regex=r"^input_").isna().all(axis=1).sum())
print("Sin features de outputs:",
      combined.filter(regex=r"^output_").isna().all(axis=1).sum())

print("Transacciones con features:", len(combined))
print("Features generadas:", len(combined.columns) - 1)

# ============================================================
# 7. AÑADIR CARACTERISTICAS DE DIFERENCIA
# ============================================================

print("\n" + "=" * 75)
print("6. DIFERENCIAS INPUT VS OUTPUT")
print("=" * 75)

# Diferencias entre medias de variables compartidas.
input_means = {
    c[len("input_"):-len("_mean")]: c
    for c in combined.columns
    if c.startswith("input_") and c.endswith("_mean")
}

output_means = {
    c[len("output_"):-len("_mean")]: c
    for c in combined.columns
    if c.startswith("output_") and c.endswith("_mean")
}

common = sorted(set(input_means) & set(output_means))

for feature in common:
    in_col = input_means[feature]
    out_col = output_means[feature]

    combined[f"diff_{feature}_mean"] = (
        combined[out_col] - combined[in_col]
    )

    combined[f"ratio_{feature}_mean"] = (
        combined[out_col] /
        (combined[in_col].abs() + 1e-8)
    )

print("Diferencias y ratios generados:", len(common) * 2)

# ============================================================
# 8. AUDITORIA
# ============================================================

print("\n" + "=" * 75)
print("7. AUDITORIA")
print("=" * 75)

coverage = {
    "transactions_original": int(tx["txId"].nunique()),
    "transactions_with_wallet_features": int(
        combined["txId"].nunique()
    ),
    "input_wallet_features": int(
        len(input_features.columns) - 1
    ),
    "output_wallet_features": int(
        len(output_features.columns) - 1
    ),
    "total_wallet_transaction_features": int(
        len(combined.columns) - 1
    ),
    "transactions_without_input_features": int(
        combined.filter(regex=r"^input_").isna().all(axis=1).sum()
    ),
    "transactions_without_output_features": int(
        combined.filter(regex=r"^output_").isna().all(axis=1).sum()
    )
}

print(json.dumps(coverage, indent=4))

# ============================================================
# 9. GUARDAR
# ============================================================

combined.to_parquet(
    RESULTS / "wallet_transaction_features.parquet",
    index=False
)

combined.to_csv(
    RESULTS / "wallet_transaction_features.csv",
    index=False
)

with open(
    RESULTS / "audit.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(coverage, f, indent=4)

print("\n" + "=" * 75)
print("FEATURE ENGINEERING FINALIZADO")
print("=" * 75)

print("Archivos guardados en:", RESULTS.resolve())
print("- wallet_transaction_features.parquet")
print("- wallet_transaction_features.csv")
print("- audit.json")
