
import pandas as pd
from pathlib import Path

BASE = Path(__file__).resolve().parent
path = BASE / "txs_features.csv"

if not path.exists():
    raise FileNotFoundError(
        f"No encuentro {path}. Comprueba el nombre del archivo."
    )

df = pd.read_csv(path, low_memory=False)

print("\n" + "=" * 80)
print("AUDITORÍA TXS_FEATURES")
print("=" * 80)

print("\nDIMENSIONES:")
print(df.shape)

print("\nCOLUMNAS:")
for i, col in enumerate(df.columns):
    print(f"{i+1:3}. {col}")

print("\nTIPOS:")
print(df.dtypes.to_string())

print("\nNULOS:")
print(df.isna().sum().sort_values(ascending=False).to_string())

print("\nDUPLICADOS EXACTOS:")
print(df.duplicated().sum())

print("\nPRIMERAS 10 FILAS:")
print(df.head(10).to_string(index=False))

print("\nESTADÍSTICAS NUMÉRICAS:")
print(df.describe(percentiles=[
    .01, .05, .25, .50, .75, .90, .95, .99
]).T.to_string())

# Buscar identificador de transacción
id_candidates = [
    c for c in df.columns
    if c.lower() in ["txid", "tx_id", "transaction_id"]
]

print("\nIDENTIFICADORES CANDIDATOS:", id_candidates)

if id_candidates:
    id_col = id_candidates[0]
    print("IDs únicos:", df[id_col].nunique())
    print("IDs duplicados:", df[id_col].duplicated().sum())

# Buscar columnas temporales
time_cols = [
    c for c in df.columns
    if any(x in c.lower() for x in ["time", "step", "block", "date"])
]

print("\nCOLUMNAS TEMPORALES:", time_cols)

for col in time_cols:
    print(f"\nDistribución de {col}:")
    print(df[col].value_counts().sort_index().head(60))

print("\nAUDITORÍA FINALIZADA")
