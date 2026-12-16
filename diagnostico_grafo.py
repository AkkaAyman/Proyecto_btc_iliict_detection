
import numpy as np
import pandas as pd
from pathlib import Path

OUT = Path("output")

print("\n========== 1. CARGA ==========")

addr = pd.read_parquet(OUT / "addresses.parquet")
graph = pd.read_parquet(OUT / "graph_features.parquet")
edges = np.load(OUT / "undirected_edges.npy")

df = addr.merge(graph, on="address", validate="one_to_one")
print("Wallets:", len(df))
print("Aristas dirigidas simétricas:", len(edges))

# Solo clases conocidas
df = df[df["class"].isin([1, 2])].copy()
df["illicit"] = (df["class"] == 1).astype(int)

print("\n========== 2. DISTRIBUCIÓN DE GRADOS ==========")

for col in ["g_undirected_degree", "g_out_degree", "g_in_degree"]:
    print(f"\n{col}")
    print(df[col].describe(percentiles=[.5, .75, .90, .95, .99]).round(2))

print("\n========== 3. HUBS ==========")

cols = [
    "address", "class", "g_undirected_degree",
    "g_out_degree", "g_in_degree",
    "total_txs", "btc_transacted_total"
]

hubs = df.nlargest(20, "g_undirected_degree")[cols]
print(hubs.to_string(index=False))

print("\n========== 4. COMPARACIÓN POR CLASE ==========")

variables = [
    "g_undirected_degree",
    "g_out_degree",
    "g_in_degree",
    "g_reciprocal_share",
    "g_repeat_ratio",
    "g_nb_mean_log_total_txs",
    "g_nb_std_log_deg",
    "g_nb_mean_log_btc_transacted_total",
    "g_sender_share",
    "g_receiver_share"
]

comparison = df.groupby("class")[variables].median().T
comparison.columns = ["Illicit (1)", "Licit (2)"]
comparison["Ratio illicit/licit"] = (
    comparison["Illicit (1)"] /
    comparison["Licit (2)"].replace(0, np.nan)
)

print(comparison.round(3).to_string())

print("\n========== 5. HOMOFILIA ==========")

# Edges are symmetric: each undirected relationship appears twice.
# Keep one direction only.
pairs = edges[edges[:, 0] < edges[:, 1]]

labels = addr.set_index("address")["class"]
node_ids = pd.Series(
    np.arange(len(addr)), index=addr["address"]
)

# Recover address order used by prep.py
# It must match the node IDs in undirected_edges.npy.
classes = addr["class"].to_numpy()

u = pairs[:, 0]
v = pairs[:, 1]

known = np.isin(classes[u], [1, 2]) & np.isin(classes[v], [1, 2])
u, v = u[known], v[known]

same = classes[u] == classes[v]
both_illicit = (classes[u] == 1) & (classes[v] == 1)
both_licit = (classes[u] == 2) & (classes[v] == 2)
mixed = ((classes[u] == 1) & (classes[v] == 2)) | (
    (classes[u] == 2) & (classes[v] == 1)
)

print("Pares conocidos:", len(u))
print("Ilícita-ilícita:", both_illicit.sum())
print("Lícita-lícita:", both_licit.sum())
print("Mixtas:", mixed.sum())
print("Proporción de pares de misma clase:", round(same.mean(), 4))

print("\n========== 6. RESULTADOS ==========")

print("Wallets ilícitas:", (df["class"] == 1).sum())
print("Wallets lícitas:", (df["class"] == 2).sum())
print("Diagnóstico terminado.")
