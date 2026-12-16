
import pandas as pd
import numpy as np

# Load original datasets
features = pd.read_csv("wallets_features.csv")
classes = pd.read_csv("wallets_classes.csv")
edges = pd.read_csv("AddrAddr_edgelist.csv")

# ------------------------------------------------------------
# 1. featuresURE STRUCTURE
# ------------------------------------------------------------

print("featuresURE SHAPE:", features.shape)
print("featuresURE COLUMNS:", features.columns.tolist())

print("\nCLASS SHAPE:", classes.shape)
print("CLASS COLUMNS:", classes.columns.tolist())

print("\nEDGE SHAPE:", edges.shape)
print("EDGE COLUMNS:", edges.columns.tolist())

# ------------------------------------------------------------
# 2. TEMPORAL INVARIANCE
# ------------------------------------------------------------

value_cols = [
    c for c in features.columns
    if c not in ["address", "Time step"]
]

nunique = features.groupby("address")[value_cols].nunique(
    dropna=False
)

changing_featuresures = (
    nunique.gt(1).sum()
    .sort_values(ascending=False)
)

print("\nVARIABLES THAT CHANGE BETWEEN STEPS:")
print(changing_featuresures.head(20))

print(
    "\nTotal featuresures that change:",
    int((changing_featuresures > 0).sum())
)

# ------------------------------------------------------------
# 3. DUPLICATE AND LABEL AUDIT
# ------------------------------------------------------------

print("\nEXACT featuresURE DUPLICATES:", features.duplicated().sum())

print(
    "DUPLICATE WALLET-CLASS PAIRS:",
    classes.duplicated().sum()
)

print(
    "DUPLICATE WALLET IDS IN CLASSES:",
    classes.iloc[:, 0].duplicated().sum()
)

print("\nLABEL DISTRIBUTION:")
print(classes.iloc[:, -1].value_counts(dropna=False))

# ------------------------------------------------------------
# 4. EDGE AUDIT
# ------------------------------------------------------------

print("\nEDGE DUPLICATES:", edges.duplicated().sum())

print("\nFIRST 10 EDGES:")
print(edges.head(10).to_string(index=False))

print("\nfeaturesURE SAMPLE:")
print(features.head(3).to_string(index=False))



#Identificadores

print("Direcciones únicas en featuresures:", features["address"].nunique())
print("Direcciones únicas en classes:", classes["address"].nunique())


print("Filas features:", len(features))
print("Filas después de eliminar duplicados exactos:",
      len(features.drop_duplicates()))



print("\n========== 2. INFORMACIÓN TEMPORAL ==========")

print("Timestep mínimo:", features["Time step"].min())
print("Timestep máximo:", features["Time step"].max())
print("Timesteps distintos:", features["Time step"].nunique())

wallet_steps = features.groupby("address")["Time step"].agg(
    first_step="min",
    last_step="max",
    n_steps="nunique"
)



print("\nDistribución de número de timesteps por wallet:")
print(wallet_steps["n_steps"].describe(
    percentiles=[0.25, 0.50, 0.75, 0.90, 0.95, 0.99]
))



print("\nWallets que aparecen en más de un timestep:",
      (wallet_steps["n_steps"] > 1).sum())

print("\n========== 3. AUDITORÍA DEL GRAFO ==========")




src = edges["input_address"]
dst = edges["output_address"]


print("Aristas originales:", len(edges))
print("Aristas dirigidas únicas:", len(edges.drop_duplicates()))
print("Self-loops:", (src == dst).sum())


edges_no_self = edges.loc[src != dst].copy()


undirected = pd.DataFrame(
    np.sort(edges_no_self.to_numpy(), axis=1),
    columns=["node_a", "node_b"]
).drop_duplicates()


print("Aristas sin self-loops:", len(edges_no_self))
print("Parejas no dirigidas únicas:", len(undirected))


#Cobertura de indentificadores



feature_ids = set(features["address"].unique())
class_ids = set(classes["address"].unique())
edge_ids = set(src.unique()).union(set(dst.unique()))


print("Direcciones del grafo:", len(edge_ids))
print("Direcciones del grafo presentes en features:",
      len(edge_ids & feature_ids))
print("Direcciones del grafo presentes en classes:",
      len(edge_ids & class_ids))
print("Direcciones con features y etiquetas:",
      len(feature_ids & class_ids))

print("\nDirecciones de features sin etiqueta:",
      len(feature_ids - class_ids))

print("\n========== FIN DE AUDITORÍA ==========")




# ============================================================
# TERCERA AUDITORÍA: RECIPROCIDAD Y SPLIT TEMPORAL
# ============================================================

# ------------------------------------------------------------
# 1. RECIPROCIDAD DEL GRAFO
# ------------------------------------------------------------

print("\n========== 1. RECIPROCIDAD ==========")

self_loops = edges[
    edges["input_address"] == edges["output_address"]
]

edges_no_self = edges[
    edges["input_address"] != edges["output_address"]
]

directed_unique = edges_no_self.drop_duplicates()

# Convertimos cada pareja en una representación canónica:
# A-B y B-A pasan a ser la misma pareja.
undirected_unique = pd.DataFrame(
    np.sort(directed_unique.to_numpy(), axis=1),
    columns=["node_a", "node_b"]
).drop_duplicates()

unique_self_loops = self_loops.drop_duplicates()

reciprocal_pairs = (
    len(directed_unique) - len(undirected_unique)
)

print("Self-loops originales:", len(self_loops))
print("Self-loops únicos:", len(unique_self_loops))
print("Relaciones dirigidas únicas sin self-loops:",
      len(directed_unique))
print("Parejas no dirigidas únicas:", len(undirected_unique))
print("Parejas con conexión en ambas direcciones:",
      reciprocal_pairs)

# ------------------------------------------------------------
# 2. DISTRIBUCIÓN TEMPORAL DE LAS ETIQUETAS
# ------------------------------------------------------------

print("\n========== 2. DISTRIBUCIÓN TEMPORAL ==========")

first_step = (
    features.groupby("address")["Time step"]
    .min()
    .rename("first_step")
    .reset_index()
)

temporal = first_step.merge(
    classes,
    on="address",
    how="left",
    validate="one_to_one"
)

temporal["period"] = np.select(
    [
        temporal["first_step"] <= 30,
        temporal["first_step"] <= 34
    ],
    [
        "Train (1-30)",
        "Validation (31-34)"
    ],
    default="Test (35-49)"
)

print("\nNúmero de wallets por periodo:")
print(temporal["period"].value_counts())

print("\nNúmero de wallets por clase y periodo:")
print(pd.crosstab(
    temporal["period"],
    temporal["class"]
))

print("\nProporción de clases dentro de cada periodo:")
print(pd.crosstab(
    temporal["period"],
    temporal["class"],
    normalize="index"
).round(4))

print("\n========== FIN ==========")
