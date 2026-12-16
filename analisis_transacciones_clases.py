
import pandas as pd
import numpy as np

addr_tx = pd.read_csv("AddrTx_edgelist.csv")
tx_addr = pd.read_csv("TxAddr_edgelist.csv")
classes = pd.read_csv("txs_classes.csv")

# Participantes únicos por transacción
inputs = (
    addr_tx.groupby("txId")["input_address"]
    .nunique()
    .rename("num_inputs")
)

outputs = (
    tx_addr.groupby("txId")["output_address"]
    .nunique()
    .rename("num_outputs")
)

df = pd.concat([inputs, outputs], axis=1).reset_index()

df = df.merge(classes, on="txId", how="left")

# Solo transacciones con ambas relaciones y etiqueta
df = df.dropna(
    subset=["num_inputs", "num_outputs", "class"]
)

df["total_participants"] = (
    df["num_inputs"] + df["num_outputs"]
)

df["output_input_ratio"] = (
    df["num_outputs"] / df["num_inputs"]
)

print("\n===== DISTRIBUCIÓN DE CLASES =====")
print(df["class"].value_counts().sort_index())

print("\n===== ESTADÍSTICAS ROBUSTAS POR CLASE =====")

for col in [
    "num_inputs",
    "num_outputs",
    "total_participants",
    "output_input_ratio"
]:
    print(f"\n--- {col} ---")

    print(
        df.groupby("class")[col]
        .agg(
            count="count",
            mean="mean",
            median="median",
            p90=lambda x: x.quantile(0.90),
            p95=lambda x: x.quantile(0.95),
            p99=lambda x: x.quantile(0.99),
            max="max"
        ).round(3)
    )

print("\n===== TRANSACCIONES EXTREMAS =====")

print(
    df.nlargest(15, "num_outputs")[
        ["txId", "class", "num_inputs", "num_outputs"]
    ].to_string(index=False)
)

print("\n===== TRANSACCIONES SIN RELACIONES =====")

all_ids = set(classes["txId"])
graph_ids = set(df["txId"])

missing = classes[~classes["txId"].isin(graph_ids)]

print("Total sin relaciones:", len(missing))
print("Distribución por clase:")
print(missing["class"].value_counts().sort_index())

print("\nANÁLISIS FINALIZADO")
