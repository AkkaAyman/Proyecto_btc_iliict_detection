
import numpy as np
import pandas as pd

OUT = "output"

addr = pd.read_parquet(f"{OUT}/addresses.parquet")
edges = np.load(f"{OUT}/undirected_edges.npy")

labels = addr["class"].to_numpy()
known_nodes = np.flatnonzero(np.isin(labels, [1, 2]))

# Pares únicos con ambos extremos conocidos
pairs = edges[edges[:, 0] < edges[:, 1]]
u, v = pairs[:, 0], pairs[:, 1]

mask = np.isin(labels[u], [1, 2]) & np.isin(labels[v], [1, 2])
u, v = u[mask], v[mask]

# Resultados observados
observed_same = np.mean(labels[u] == labels[v])
observed_ii = np.mean((labels[u] == 1) & (labels[v] == 1))

print("Homofilia observada:", round(observed_same, 5))
print("Proporción ilícita-ilícita:", round(observed_ii, 5))

# 199 permutaciones aleatorias
rng = np.random.default_rng(42)
same_results = []
ii_results = []

original_known_labels = labels[known_nodes].copy()

for i in range(199):
    permuted = labels.copy()
    permuted[known_nodes] = rng.permutation(original_known_labels)

    same_results.append(np.mean(permuted[u] == permuted[v]))
    ii_results.append(np.mean(
        (permuted[u] == 1) & (permuted[v] == 1)
    ))

same_results = np.array(same_results)
ii_results = np.array(ii_results)

p_same = (1 + np.sum(same_results >= observed_same)) / 200
p_ii = (1 + np.sum(ii_results >= observed_ii)) / 200

print("\n===== RESULTADOS DE PERMUTACIÓN =====")
print("Homofilia aleatoria media:", round(same_results.mean(), 5))
print("Homofilia aleatoria std:", round(same_results.std(), 5))
print("Homofilia observada:", round(observed_same, 5))
print("p-value homofilia:", p_same)

print("\nIlícita-ilícita aleatoria media:", round(ii_results.mean(), 6))
print("Ilícita-ilícita observada:", round(observed_ii, 6))
print("p-value ilícita-ilícita:", p_ii)

print("\nExperimento terminado.")
