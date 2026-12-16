
import pandas as pd
import numpy as np

g = pd.read_parquet("output/graph_features.parquet")
a = pd.read_parquet("output/addresses.parquet")

print("=" * 65)
print("1. NULOS POR VARIABLE")
print("=" * 65)

nulls = g.isna().sum()
nulls = nulls[nulls > 0].sort_values(ascending=False)

print(nulls.to_string())

print("\nPorcentaje de nulos:")
print((nulls / len(g) * 100).round(2).to_string())

print("\n" + "=" * 65)
print("2. VARIABLES DE GRADO")
print("=" * 65)

degree_cols = [
    "g_out_degree",
    "g_in_degree",
    "g_degree",
    "g_undirected_degree"
]

print(g[degree_cols].describe())
print("\nWallets con grado cero:")
print((g[degree_cols] == 0).sum())

print("\n" + "=" * 65)
print("3. RELACIÓN ENTRE GRADO Y NULOS")
print("=" * 65)

neighbor_cols = [c for c in g.columns if "_nb_" in c]

zero_degree = g["g_undirected_degree"] == 0

print("Wallets con grado no dirigido cero:", zero_degree.sum())
print("Nulos en características vecinales, grado cero:")
print(g.loc[zero_degree, neighbor_cols].isna().sum().sum())

print("Nulos en características vecinales, grado positivo:")
print(g.loc[~zero_degree, neighbor_cols].isna().sum().sum())

print("\n" + "=" * 65)
print("4. NULOS POR CLASE")
print("=" * 65)

merged = g.merge(
    a[["address", "class"]],
    on="address",
    how="left"
)

print(
    merged.groupby("class")[neighbor_cols]
    .apply(lambda x: x.isna().sum().sum())
)

print("\nWallets por clase:")
print(merged["class"].value_counts())

print("\n" + "=" * 65)
print("5. EJEMPLOS")
print("=" * 65)

print(
    g.loc[
        g[neighbor_cols].isna().any(axis=1),
        ["address", "g_undirected_degree"] + neighbor_cols[:5]
    ].head(10).to_string(index=False)
)
