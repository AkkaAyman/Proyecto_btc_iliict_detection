
import pandas as pd
from pathlib import Path

BASE = Path(__file__).resolve().parent
OUT = BASE / "output" / "transaction_graph_experiments"

file = OUT / "importance_B_ORIGINAL_PLUS_GRAPH_LightGBM.csv"

df = pd.read_csv(file).sort_values(
    "importance", ascending=False
)

graph = df[df["feature"].str.startswith("g_")]
original = df[~df["feature"].str.startswith("g_")]

print("\n" + "=" * 65)
print("IMPORTANCIA DE CARACTERÍSTICAS")
print("=" * 65)

print("\nTOP 25 GLOBAL:")
print(df.head(25).to_string(index=False))

print("\nTOP 25 CARACTERÍSTICAS DEL GRAFO:")
print(graph.head(25).to_string(index=False))

print("\nRESUMEN:")
print("Características originales:", len(original))
print("Características del grafo:", len(graph))

total_importance = df["importance"].sum()

print(
    "Importancia relativa del grafo:",
    round(graph["importance"].sum() / total_importance, 4)
)

print(
    "Importancia relativa original:",
    round(original["importance"].sum() / total_importance, 4)
)

print("\nCARACTERÍSTICAS DEL GRAFO CON IMPORTANCIA CERO:")
print(int((graph["importance"] == 0).sum()))
