
import pandas as pd
import numpy as np
from pathlib import Path

BASE = Path(__file__).resolve().parent

FILES = {
    "edges": BASE / "txs_edgelist.csv",
    "features": BASE / "txs_features.csv",
    "classes": BASE / "txs_classes.csv",
}

print("=" * 80)
print("AUDITORÍA DEL GRAFO DE TRANSACCIONES")
print("=" * 80)

# 1. Cargar archivos
for name, path in FILES.items():
    if not path.exists():
        raise FileNotFoundError(f"No se encuentra: {path}")

edges = pd.read_csv(FILES["edges"])
features = pd.read_csv(FILES["features"])
classes = pd.read_csv(FILES["classes"])

# 2. Estructura
print("\n1. DIMENSIONES")
print("Edges:", edges.shape)
print("Features:", features.shape)
print("Classes:", classes.shape)

print("\n2. COLUMNAS DEL GRAFO")
print(edges.columns.tolist())
print("\nTipos:")
print(edges.dtypes)
print("\nPrimeras filas:")
print(edges.head(10).to_string(index=False))

# 3. Calidad
print("\n3. CALIDAD DE LOS DATOS")
print("Nulos por columna:")
print(edges.isna().sum())
print("Duplicados exactos:", edges.duplicated().sum())

if edges.shape[1] < 2:
    raise ValueError("El archivo de aristas necesita al menos dos columnas.")

c1, c2 = edges.columns[:2]
e = edges[[c1, c2]].dropna().copy()

print("\n4. ESTRUCTURA DE LAS ARISTAS")
print("Columna origen candidata:", c1)
print("Columna destino candidata:", c2)
print("Aristas válidas:", len(e))
print("Nodos únicos:", pd.unique(e.to_numpy().ravel()).size)
print("Orígenes únicos:", e[c1].nunique())
print("Destinos únicos:", e[c2].nunique())
print("Self-loops:", (e[c1] == e[c2]).sum())
print("Pares dirigidos únicos:", e.drop_duplicates().shape[0])

# 5. Comparar IDs con las transacciones
feature_ids = set(features["txId"].astype(str))
class_ids = set(classes["txId"].astype(str))

source_ids = set(e[c1].astype(str))
target_ids = set(e[c2].astype(str))
graph_ids = source_ids | target_ids

print("\n5. COBERTURA DE IDENTIFICADORES")
print("IDs en features:", len(feature_ids))
print("IDs en classes:", len(class_ids))
print("Nodos del grafo:", len(graph_ids))
print("Nodos presentes en features:", len(graph_ids & feature_ids))
print("Nodos fuera de features:", len(graph_ids - feature_ids))
print("Transacciones de features presentes en grafo:",
      len(feature_ids & graph_ids))
print("Transacciones de features sin aristas:",
      len(feature_ids - graph_ids))

# 6. Distribución temporal de las transacciones
print("\n6. TIMESTEPS")
print(features["Time step"].value_counts().sort_index().to_string())

# 7. Grados
out_degree = e.groupby(c1)[c2].nunique()
in_degree = e.groupby(c2)[c1].nunique()

print("\n7. DISTRIBUCIÓN DE GRADOS")
print("\nOut-degree:")
print(out_degree.describe(percentiles=[.5, .9, .95, .99]))

print("\nIn-degree:")
print(in_degree.describe(percentiles=[.5, .9, .95, .99]))

# 8. Guardar resumen de grados
degree = pd.DataFrame({
    "node": sorted(graph_ids),
})

degree["out_degree"] = degree["node"].map(out_degree).fillna(0)
degree["in_degree"] = degree["node"].map(in_degree).fillna(0)
degree["total_degree"] = degree["out_degree"] + degree["in_degree"]

out_dir = BASE / "output"
out_dir.mkdir(exist_ok=True)

degree.to_csv(
    out_dir / "transaction_graph_degree_audit.csv",
    index=False
)

print("\nArchivo guardado:")
print(out_dir / "transaction_graph_degree_audit.csv")

print("\nAUDITORÍA FINALIZADA")
