from pathlib import Path
import pandas as pd
import numpy as np

output = Path("output")

print("ARCHIVOS GENERADOS:")
for f in output.iterdir():
    print(f.name, f.stat().st_size / (1024**2), "MB")

print("\nARCHIVOS PARQUET:")
for f in output.glob("*.parquet"):
    df = pd.read_parquet(f)

    print("\n", f.name)
    print("Shape:", df.shape)
    print("Columnas:", df.columns.tolist())
    print("Duplicados:", df.duplicated().sum())
    print("Nulos:", df.isna().sum().sum())

    numeric = df.select_dtypes(include=np.number)
    print("Infinitos:", np.isinf(numeric).sum().sum())