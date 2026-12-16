
import numpy as np
import pandas as pd
from pathlib import Path

OUT = Path("output")

addr = pd.read_parquet(OUT / "addresses.parquet")
edges = np.load(OUT / "undirected_edges.npy")

# Etiquetas: 1 ilícita, 2 lícita, 3 desconocida
labels = addr["class"].to_numpy()
N = len(labels)

# Una sola copia de cada relación no dirigida
pairs = edges[edges[:, 0] < edges[:, 1]]
u, v = pairs[:, 0], pairs[:, 1]

# Solo relaciones entre wallets conocidas
known = np.isin(labels[u], [1, 2]) & np.isin(labels[v], [1, 2])
u, v = u[known], v[known]

# Vecinos ilícitos y número de vecinos conocidos
illicit_neighbor_count = np.zeros(N)
known_neighbor_count = np.zeros(N)

np.add.at(known_neighbor_count, u, 1)
np.add.at(known_neighbor_count, v, 1)

np.add.at(illicit_neighbor_count, u, (labels[v] == 1))
np.add.at(illicit_neighbor_count, v, (labels[u] == 1))

rate = np.divide(
    illicit_neighbor_count,
    known_neighbor_count,
    out=np.full(N, np.nan),
    where=known_neighbor_count > 0
)

df = pd.DataFrame({
    "class": labels,
    "illicit_neighbor_rate": rate,
    "known_degree": known_neighbor_count
})

print("\n===== TASA DE VECINOS ILÍCITOS =====")
print(df[df["class"].isin([1, 2])].groupby("class")[
    "illicit_neighbor_rate"
].describe().round(4))

print("\n===== HOMOFILIA OBSERVADA =====")
observed = np.mean(labels[u] == labels[v])
print("Proporción misma clase:", round(observed, 5))

print("\n===== DISTRIBUCIÓN DE CONEXIONES =====")
print(df[df["class"].isin([1, 2])].groupby("class")[
    "known_degree"
].describe().round(2))

print("\n===== RESULTADO =====")
print("Pares analizados:", len(u))
print("Wallets con vecinos conocidos:", df["known_degree"].gt(0).sum())
print("Experimento terminado.")
