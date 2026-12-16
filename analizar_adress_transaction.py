
from pathlib import Path
import pandas as pd
import numpy as np

BASE = Path(__file__).resolve().parent

OUT = BASE / "output" / "address_transaction_experiments"

# ============================================================
# 1. IMPORTANCIA DE LAS CARACTERISTICAS
# ============================================================

print("\n" + "=" * 70)
print("1. IMPORTANCIA DEL MODELO ADDRESS-TRANSACTION")
print("=" * 70)

file = OUT / (
    "importance_B_ORIGINAL_PLUS_ADDRTX_LightGBM.csv"
)

importance = pd.read_csv(file).sort_values(
    "importance", ascending=False
)

graph = importance[
    importance["feature"].str.startswith("at_")
]

original = importance[
    ~importance["feature"].str.startswith("at_")
]

total = importance["importance"].sum()

print("\nTOP 20 GLOBAL:")
print(importance.head(20).to_string(index=False))

print("\nTOP 20 ADDRESS-TRANSACTION:")
print(graph.head(20).to_string(index=False))

print("\nRESUMEN DE IMPORTANCIA")
print("Original:", round(original["importance"].sum() / total, 4))
print("Address-Transaction:", round(graph["importance"].sum() / total, 4))
print("Variables Address-Transaction:", len(graph))
print("Variables Address-Transaction con importancia cero:",
      int((graph["importance"] == 0).sum()))

# Importancia agrupada por tipo de dirección y estadístico.
graph["role"] = graph["feature"].str.extract(
    r"at_(input|output)_"
)[0]

print("\nIMPORTANCIA POR TIPO DE DIRECCION:")
print(
    graph.groupby("role")["importance"]
    .agg(["sum", "mean", "count"])
    .to_string()
)

# ============================================================
# 2. AUDITORIA DE LOS CONTEOS
# ============================================================

print("\n" + "=" * 70)
print("2. AUDITORIA DE CONTEOS")
print("=" * 70)

features = pd.read_csv(BASE / "txs_features.csv")

addr_tx = pd.read_csv(BASE / "AddrTx_edgelist.csv")
tx_addr = pd.read_csv(BASE / "TxAddr_edgelist.csv")

input_counts = (
    addr_tx.groupby("txId")["input_address"]
    .agg(["count", "nunique"])
    .reset_index()
)

output_counts = (
    tx_addr.groupby("txId")["output_address"]
    .agg(["count", "nunique"])
    .reset_index()
)

input_counts = input_counts.rename(columns={
    "count": "calculated_input_count",
    "nunique": "calculated_input_unique"
})

output_counts = output_counts.rename(columns={
    "count": "calculated_output_count",
    "nunique": "calculated_output_unique"
})

comparison = features[
    [
        "txId",
        "num_input_addresses",
        "num_output_addresses"
    ]
].merge(input_counts, on="txId", how="left")

comparison = comparison.merge(
    output_counts, on="txId", how="left"
)

for col in [
    "calculated_input_count",
    "calculated_input_unique",
    "calculated_output_count",
    "calculated_output_unique"
]:
    comparison[col] = comparison[col].fillna(0)

comparison["input_difference"] = (
    comparison["calculated_input_count"]
    - comparison["num_input_addresses"]
)

comparison["output_difference"] = (
    comparison["calculated_output_count"]
    - comparison["num_output_addresses"]
)

print("\nENTRADAS:")
print(comparison["input_difference"].describe())

print("\nSALIDAS:")
print(comparison["output_difference"].describe())

print("\nTRANSACCIONES CON DIFERENCIA EN ENTRADAS:")
print(
    int((comparison["input_difference"].abs() > 0.001).sum())
)

print("\nTRANSACCIONES CON DIFERENCIA EN SALIDAS:")
print(
    int((comparison["output_difference"].abs() > 0.001).sum())
)

print("\nEJEMPLOS DE DIFERENCIAS:")
print(
    comparison[
        (comparison["input_difference"].abs() > 0.001)
        | (comparison["output_difference"].abs() > 0.001)
    ].head(20).to_string(index=False)
)

comparison.to_csv(
    OUT / "address_count_audit.csv",
    index=False
)

print("\nAuditoria guardada:", OUT / "address_count_audit.csv")
