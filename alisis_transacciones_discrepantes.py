
from pathlib import Path
import pandas as pd
import numpy as np

BASE = Path(__file__).resolve().parent
OUT = BASE / "auditoria_address_transaction"

# Archivos
tx_features = pd.read_csv(BASE / "txs_features.csv")
tx_classes = pd.read_csv(BASE / "txs_classes.csv")
wallets = pd.read_csv(BASE / "wallets_features.csv")
addr_tx = pd.read_csv(BASE / "AddrTx_edgelist.csv")
tx_addr = pd.read_csv(BASE / "TxAddr_edgelist.csv")
comparison = pd.read_csv(
    OUT / "comparacion_recuentos_y_cobertura.csv"
)

# Normalización
for df, cols in [
    (tx_features, ["txId"]),
    (tx_classes, ["txId"]),
    (addr_tx, ["txId", "input_address"]),
    (tx_addr, ["txId", "output_address"]),
    (comparison, ["txId"]),
]:
    for col in cols:
        df[col] = df[col].astype("string").str.strip()

wallets["address"] = wallets["address"].astype("string").str.strip()

# Seleccionar las 15 transacciones con mayores discrepancias
comparison["total_difference"] = (
    comparison["input_difference"].abs()
    + comparison["output_difference"].abs()
)

top = comparison.sort_values(
    "total_difference", ascending=False
).head(15).copy()

# Incorporar timestep y clase
top = top.merge(
    tx_features[["txId", "Time step"]],
    on="txId", how="left"
)

top = top.merge(
    tx_classes[["txId", "class"]],
    on="txId", how="left"
)

print("=" * 90)
print("ANÁLISIS FORENSE DE TRANSACCIONES CON DISCREPANCIAS")
print("=" * 90)

print("\nTOP 15 TRANSACCIONES")
print(
    top[[
        "txId", "Time step", "class",
        "num_input_addresses", "inputs_graph",
        "num_output_addresses", "outputs_graph",
        "input_difference", "output_difference"
    ]].to_string(index=False)
)

# Examinar direcciones conectadas a cada transacción
details = []

for _, row in top.iterrows():
    txid = row["txId"]

    inputs = addr_tx.loc[
        addr_tx["txId"] == txid, "input_address"
    ].dropna().unique()

    outputs = tx_addr.loc[
        tx_addr["txId"] == txid, "output_address"
    ].dropna().unique()

    input_wallets = wallets[
        wallets["address"].isin(inputs)
    ]
    output_wallets = wallets[
        wallets["address"].isin(outputs)
    ]

    details.append({
        "txId": txid,
        "timestep": row["Time step"],
        "class": row["class"],
        "feature_inputs": row["num_input_addresses"],
        "distinct_graph_inputs": len(inputs),
        "feature_outputs": row["num_output_addresses"],
        "distinct_graph_outputs": len(outputs),
        "input_wallet_rows": len(input_wallets),
        "distinct_input_wallets": input_wallets["address"].nunique(),
        "output_wallet_rows": len(output_wallets),
        "distinct_output_wallets": output_wallets["address"].nunique(),
        "input_addresses": " | ".join(map(str, inputs)),
        "output_addresses": " | ".join(map(str, outputs)),
    })

details = pd.DataFrame(details)

details.to_csv(
    OUT / "detalle_top15_transacciones.csv",
    index=False
)

print("\n" + "=" * 90)
print("DETALLE DE DIRECCIONES")
print("=" * 90)

for _, row in details.iterrows():
    print(f"\nTRANSACCIÓN: {row['txId']}")
    print(
        f"Timestep: {row['timestep']} | "
        f"Clase: {row['class']}"
    )
    print(
        f"Inputs: feature={row['feature_inputs']} | "
        f"direcciones distintas en grafo={row['distinct_graph_inputs']}"
    )
    print(
        f"Outputs: feature={row['feature_outputs']} | "
        f"direcciones distintas en grafo={row['distinct_graph_outputs']}"
    )
    print("Direcciones input:", row["input_addresses"])
    print("Direcciones output:", row["output_addresses"])

# Distribución general de discrepancias por clase
print("\n" + "=" * 90)
print("DISCREPANCIAS POR CLASE")
print("=" * 90)

class_summary = (
    comparison.merge(
        tx_classes[["txId", "class"]],
        on="txId",
        how="left"
    )
    .groupby("class")
    .agg(
        transactions=("txId", "count"),
        input_differences=(
            "input_difference",
            lambda x: (x != 0).sum()
        ),
        output_differences=(
            "output_difference",
            lambda x: (x != 0).sum()
        ),
        mean_input_difference=("input_difference", "mean"),
        mean_output_difference=("output_difference", "mean"),
    )
)

print(class_summary.to_string())

class_summary.to_csv(
    OUT / "discrepancias_por_clase.csv"
)

print("\nAuditoría terminada.")
print("Archivos guardados en:", OUT)
