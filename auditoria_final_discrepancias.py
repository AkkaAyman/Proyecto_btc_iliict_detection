
from pathlib import Path
import pandas as pd

BASE = Path(__file__).resolve().parent
OUT = BASE / "auditoria_address_transaction"

df = pd.read_csv(
    OUT / "comparacion_recuentos_y_cobertura.csv"
)
classes = pd.read_csv(BASE / "txs_classes.csv")
features = pd.read_csv(BASE / "txs_features.csv",
                       usecols=["txId", "Time step"])

df = df.merge(classes, on="txId", how="left")
df = df.merge(features, on="txId", how="left")

# Transacciones con relaciones en ambos sentidos
df["has_input"] = df["inputs_graph"] > 0
df["has_output"] = df["outputs_graph"] > 0
df["has_both"] = df["has_input"] & df["has_output"]

df["input_diff"] = df["input_difference"] != 0
df["output_diff"] = df["output_difference"] != 0

print("=" * 75)
print("1. COBERTURA DE RELACIONES")
print("=" * 75)

print("Total:", len(df))
print("Con input:", df["has_input"].sum())
print("Con output:", df["has_output"].sum())
print("Con ambos:", df["has_both"].sum())
print("Sin ninguno:", (~df["has_input"] & ~df["has_output"]).sum())

print("\n" + "=" * 75)
print("2. DISCREPANCIAS POR CLASE: TODAS LAS TRANSACCIONES")
print("=" * 75)

print(
    df.groupby("class").agg(
        transactions=("txId", "count"),
        input_diff=("input_diff", "sum"),
        output_diff=("output_diff", "sum")
    ).to_string()
)

# Repetir excluyendo transacciones sin relaciones
valid = df[df["has_both"]].copy()

print("\n" + "=" * 75)
print("3. DISCREPANCIAS POR CLASE: SOLO CON AMBAS RELACIONES")
print("=" * 75)

print(
    valid.groupby("class").agg(
        transactions=("txId", "count"),
        input_diff=("input_diff", "sum"),
        output_diff=("output_diff", "sum"),
        mean_input_difference=("input_difference", "mean"),
        mean_output_difference=("output_difference", "mean")
    ).to_string()
)

print("\n" + "=" * 75)
print("4. DISCREPANCIAS POR TIMESTEP: SOLO CON AMBAS RELACIONES")
print("=" * 75)

print(
    valid.groupby("Time step").agg(
        transactions=("txId", "count"),
        input_diff=("input_diff", "sum"),
        output_diff=("output_diff", "sum"),
        mean_input_difference=("input_difference", "mean"),
        mean_output_difference=("output_difference", "mean")
    ).to_string()
)

# Casos extremos con relaciones completas
print("\n" + "=" * 75)
print("5. TOP 20 DIFERENCIAS REALES")
print("=" * 75)

valid["total_abs_diff"] = (
    valid["input_difference"].abs()
    + valid["output_difference"].abs()
)

print(
    valid.sort_values("total_abs_diff", ascending=False)[
        [
            "txId", "Time step", "class",
            "num_input_addresses", "inputs_graph",
            "num_output_addresses", "outputs_graph",
            "input_difference", "output_difference"
        ]
    ].head(20).to_string(index=False)
)

valid.to_csv(
    OUT / "discrepancias_solo_transacciones_con_relaciones.csv",
    index=False
)

print("\nAuditoría finalizada.")
