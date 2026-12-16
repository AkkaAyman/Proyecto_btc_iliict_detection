
from pathlib import Path
import json
import pandas as pd
import numpy as np

# ============================================================
# CONFIGURACIÓN
# ============================================================

BASE = Path(__file__).resolve().parent
OUT = BASE / "auditoria_address_transaction"
OUT.mkdir(exist_ok=True)

FILES = {
    "tx_features": BASE / "txs_features.csv",
    "wallet_features": BASE / "wallets_features.csv",
    "addr_tx": BASE / "AddrTx_edgelist.csv",
    "tx_addr": BASE / "TxAddr_edgelist.csv",
}

for name, path in FILES.items():
    if not path.exists():
        raise FileNotFoundError(f"No encuentro {name}: {path}")

def load_csv(path):
    df = pd.read_csv(path, low_memory=False)
    df.columns = df.columns.astype(str).str.strip()
    return df

def normalize_id(series):
    # Evita comparar, por ejemplo, 12345 con 12345.0
    return series.astype("string").str.strip()

def find_column(df, candidates, description):
    for col in candidates:
        if col in df.columns:
            return col
    raise ValueError(
        f"No encuentro la columna de {description}. "
        f"Columnas disponibles: {list(df.columns)}"
    )

print("=" * 80)
print("AUDITORÍA DE DISCREPANCIAS ADDRESS-TRANSACTION")
print("=" * 80)

# ============================================================
# 1. CARGA
# ============================================================

tx = load_csv(FILES["tx_features"])
wallets = load_csv(FILES["wallet_features"])
at = load_csv(FILES["addr_tx"])
ta = load_csv(FILES["tx_addr"])

tx_id_col = find_column(tx, ["txId", "tx_id"], "ID de transacción")
at_tx_col = find_column(at, ["txId", "tx_id"], "txId de AddrTx")
at_addr_col = find_column(
    at, ["input_address", "address", "addr"],
    "dirección de entrada en AddrTx"
)
ta_tx_col = find_column(ta, ["txId", "tx_id"], "txId de TxAddr")
ta_addr_col = find_column(
    ta, ["output_address", "address", "addr"],
    "dirección de salida en TxAddr"
)

# En wallets_features, normalmente la primera columna identifica
# la dirección. La mostramos para que quede documentada.
wallet_id_col = wallets.columns[0]

print("\nDIMENSIONES")
print("txs_features:", tx.shape)
print("wallets_features:", wallets.shape)
print("AddrTx:", at.shape)
print("TxAddr:", ta.shape)

print("\nCOLUMNAS IDENTIFICADORAS")
print("tx_features:", tx_id_col)
print("wallet_features:", wallet_id_col)
print("AddrTx:", at_addr_col, "->", at_tx_col)
print("TxAddr:", ta_tx_col, "->", ta_addr_col)

# Normalizar IDs
tx[tx_id_col] = normalize_id(tx[tx_id_col])
wallets[wallet_id_col] = normalize_id(wallets[wallet_id_col])
at[at_tx_col] = normalize_id(at[at_tx_col])
at[at_addr_col] = normalize_id(at[at_addr_col])
ta[ta_tx_col] = normalize_id(ta[ta_tx_col])
ta[ta_addr_col] = normalize_id(ta[ta_addr_col])

# ============================================================
# 2. COMPROBAR COBERTURA DE DIRECCIONES
# ============================================================

wallet_ids = set(wallets[wallet_id_col].dropna())
input_ids = set(at[at_addr_col].dropna())
output_ids = set(ta[ta_addr_col].dropna())
all_relation_addresses = input_ids | output_ids

input_missing_wallet = input_ids - wallet_ids
output_missing_wallet = output_ids - wallet_ids
relation_missing_wallet = all_relation_addresses - wallet_ids

print("\n" + "=" * 80)
print("2. COBERTURA DE DIRECCIONES")
print("=" * 80)

print(f"Wallets en wallets_features: {len(wallet_ids):,}")
print(f"Direcciones en AddrTx:       {len(input_ids):,}")
print(f"Direcciones en TxAddr:       {len(output_ids):,}")
print(f"Direcciones únicas relaciones: {len(all_relation_addresses):,}")

print(f"\nInput addresses que NO están en wallets_features: "
      f"{len(input_missing_wallet):,}")
print(f"Output addresses que NO están en wallets_features: "
      f"{len(output_missing_wallet):,}")
print(f"Direcciones únicas ausentes de wallets_features: "
      f"{len(relation_missing_wallet):,}")

if len(input_ids):
    print("Porcentaje input ausente:",
          round(100 * len(input_missing_wallet) / len(input_ids), 4), "%")
if len(output_ids):
    print("Porcentaje output ausente:",
          round(100 * len(output_missing_wallet) / len(output_ids), 4), "%")

pd.DataFrame({"address": sorted(input_missing_wallet)}).to_csv(
    OUT / "input_addresses_no_wallet_features.csv", index=False
)
pd.DataFrame({"address": sorted(output_missing_wallet)}).to_csv(
    OUT / "output_addresses_no_wallet_features.csv", index=False
)

# ============================================================
# 3. CONTAR INPUTS Y OUTPUTS POR TRANSACCIÓN
# ============================================================

input_counts = (
    at.groupby(at_tx_col)[at_addr_col]
    .nunique()
    .rename("inputs_graph")
)

output_counts = (
    ta.groupby(ta_tx_col)[ta_addr_col]
    .nunique()
    .rename("outputs_graph")
)

counts = pd.concat([input_counts, output_counts], axis=1).fillna(0)
counts = counts.reset_index().rename(columns={at_tx_col: "txId"})
counts["inputs_graph"] = counts["inputs_graph"].astype(int)
counts["outputs_graph"] = counts["outputs_graph"].astype(int)

# Unir con los recuentos de txs_features
tx_counts = tx[[tx_id_col]].copy()
tx_counts = tx_counts.rename(columns={tx_id_col: "txId"})

input_feature_col = "num_input_addresses"
output_feature_col = "num_output_addresses"

for col in [input_feature_col, output_feature_col]:
    if col not in tx.columns:
        raise ValueError(
            f"No encuentro {col} en txs_features. "
            f"Columnas: {list(tx.columns)}"
        )

tx_counts[input_feature_col] = pd.to_numeric(
    tx[input_feature_col], errors="coerce"
).values
tx_counts[output_feature_col] = pd.to_numeric(
    tx[output_feature_col], errors="coerce"
).values

comparison = tx_counts.merge(counts, on="txId", how="left")
comparison[["inputs_graph", "outputs_graph"]] = (
    comparison[["inputs_graph", "outputs_graph"]].fillna(0)
)

comparison["inputs_graph"] = comparison["inputs_graph"].astype(int)
comparison["outputs_graph"] = comparison["outputs_graph"].astype(int)

comparison["input_difference"] = (
    comparison["inputs_graph"] - comparison[input_feature_col]
)
comparison["output_difference"] = (
    comparison["outputs_graph"] - comparison[output_feature_col]
)

comparison["input_abs_difference"] = comparison["input_difference"].abs()
comparison["output_abs_difference"] = comparison["output_difference"].abs()

# ============================================================
# 4. RESUMEN DE DISCREPANCIAS
# ============================================================

print("\n" + "=" * 80)
print("3. COMPARACIÓN DE RECUENTOS")
print("=" * 80)


def report_difference(graph_col, feature_col, diff_col, name):
    valid = comparison[
        ["txId", graph_col, feature_col, diff_col]
    ].dropna()

    different = valid[valid[diff_col] != 0]

    print(f"\n{name}")
    print("Transacciones comparables:", f"{len(valid):,}")
    print("Transacciones con diferencias:", f"{len(different):,}")
    print("Diferencia media (grafo - feature):",
          round(valid[diff_col].mean(), 4))
    print("Diferencia mediana:",
          round(valid[diff_col].median(), 4))
    print("Diferencia mínima:", valid[diff_col].min())
    print("Diferencia máxima:", valid[diff_col].max())
    print("Grafo > feature:",
          int((valid[diff_col] > 0).sum()))
    print("Grafo < feature:",
          int((valid[diff_col] < 0).sum()))
    print("Iguales:", int((valid[diff_col] == 0).sum()))

    print("\nEjemplos con mayor discrepancia:")

    print(
        different.assign(
            abs_diff=different[diff_col].abs()
        )
        .sort_values("abs_diff", ascending=False)
        [["txId", feature_col, graph_col, diff_col]]
        .head(15)
        .to_string(index=False)
    )

report_difference(
    "inputs_graph", input_feature_col, "input_difference", "INPUTS"
)
report_difference(
    "outputs_graph", output_feature_col, "output_difference", "OUTPUTS"
)

# Guardar comparación completa
comparison.to_csv(
    OUT / "comparacion_recuentos_por_transaccion.csv",
    index=False
)

# Guardar solo las discrepancias
differences = comparison[
    (comparison["input_difference"] != 0) |
    (comparison["output_difference"] != 0)
].copy()

differences.to_csv(
    OUT / "transacciones_con_discrepancias.csv",
    index=False
)

# ============================================================
# 5. COMPROBAR TRANSACCIONES SIN RELACIONES
# ============================================================

tx_ids = set(tx_counts["txId"].dropna())
at_tx_ids = set(at[at_tx_col].dropna())
ta_tx_ids = set(ta[ta_tx_col].dropna())

no_input = tx_ids - at_tx_ids
no_output = tx_ids - ta_tx_ids
no_relations = tx_ids - (at_tx_ids | ta_tx_ids)

print("\n" + "=" * 80)
print("4. TRANSACCIONES SIN RELACIONES")
print("=" * 80)
print("Transacciones sin input en AddrTx:", f"{len(no_input):,}")
print("Transacciones sin output en TxAddr:", f"{len(no_output):,}")
print("Transacciones sin ninguna relación:", f"{len(no_relations):,}")

# ============================================================
# 6. ¿LAS DIRECCIONES AUSENTES EXPLICAN LAS DIFERENCIAS?
# ============================================================

at_check = at.copy()
at_check["address_in_wallet_features"] = at_check[at_addr_col].isin(wallet_ids)

ta_check = ta.copy()
ta_check["address_in_wallet_features"] = ta_check[ta_addr_col].isin(wallet_ids)

missing_input_per_tx = (
    at_check[~at_check["address_in_wallet_features"]]
    .groupby(at_tx_col)[at_addr_col]
    .nunique()
    .rename("input_addresses_missing_wallet")
)

missing_output_per_tx = (
    ta_check[~ta_check["address_in_wallet_features"]]
    .groupby(ta_tx_col)[ta_addr_col]
    .nunique()
    .rename("output_addresses_missing_wallet")
)

comparison = comparison.merge(
    missing_input_per_tx,
    left_on="txId", right_index=True, how="left"
)
comparison = comparison.merge(
    missing_output_per_tx,
    left_on="txId", right_index=True, how="left"
)

comparison[
    ["input_addresses_missing_wallet", "output_addresses_missing_wallet"]
] = comparison[
    ["input_addresses_missing_wallet", "output_addresses_missing_wallet"]
].fillna(0).astype(int)

comparison.to_csv(
    OUT / "comparacion_recuentos_y_cobertura.csv",
    index=False
)

print("\n" + "=" * 80)
print("5. ¿CUÁNTAS DIRECCIONES AUSENTES HAY POR TRANSACCIÓN?")
print("=" * 80)

print(
    "Transacciones con inputs ausentes del dataset de wallets:",
    int((comparison["input_addresses_missing_wallet"] > 0).sum())
)
print(
    "Transacciones con outputs ausentes del dataset de wallets:",
    int((comparison["output_addresses_missing_wallet"] > 0).sum())
)

# ============================================================
# 7. RESUMEN FINAL JSON
# ============================================================

summary = {
    "dimensions": {
        "tx_features": list(tx.shape),
        "wallet_features": list(wallets.shape),
        "addr_tx": list(at.shape),
        "tx_addr": list(ta.shape),
    },
    "coverage": {
        "wallet_addresses": len(wallet_ids),
        "input_addresses": len(input_ids),
        "output_addresses": len(output_ids),
        "input_missing_wallet_features": len(input_missing_wallet),
        "output_missing_wallet_features": len(output_missing_wallet),
        "unique_relation_addresses_missing_wallet_features":
            len(relation_missing_wallet),
    },
    "transactions": {
        "total": len(tx_ids),
        "without_input_relation": len(no_input),
        "without_output_relation": len(no_output),
        "without_any_relation": len(no_relations),
    },
    "discrepancies": {
        "transactions_with_any_difference": len(differences),
        "transactions_with_input_difference":
            int((comparison["input_difference"] != 0).sum()),
        "transactions_with_output_difference":
            int((comparison["output_difference"] != 0).sum()),
    }
}

with open(OUT / "resumen_auditoria.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=4, ensure_ascii=False)

print("\n" + "=" * 80)
print("AUDITORÍA FINALIZADA")
print("=" * 80)
print("Resultados guardados en:")
print(OUT.resolve())
print("\nArchivos principales:")
print("- resumen_auditoria.json")
print("- comparacion_recuentos_por_transaccion.csv")
print("- comparacion_recuentos_y_cobertura.csv")
print("- transacciones_con_discrepancias.csv")
print("- input_addresses_no_wallet_features.csv")
print("- output_addresses_no_wallet_features.csv")
