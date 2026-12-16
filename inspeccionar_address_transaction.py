
from pathlib import Path
import pandas as pd

path = Path(
    "output/address_transaction_experiments/"
    "address_transaction_features.csv"
)

df = pd.read_csv(path, nrows=5)

print("=" * 70)
print("AUDITORIA ADDRESS-TRANSACTION")
print("=" * 70)

print("Archivo:", path.resolve())
print("Columnas:", len(df.columns))
print("Columnas disponibles:")

for c in df.columns:
    print(" -", c)

print("\nPrimeras filas:")
print(df.head().to_string())

print("\n¿Tiene txId?", "txId" in df.columns)
print("¿Tiene Time step?", "Time step" in df.columns)
