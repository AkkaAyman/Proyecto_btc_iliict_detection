
import pandas as pd

# Cargar archivos
addr_tx = pd.read_csv("AddrTx_edgelist.csv")
tx_addr = pd.read_csv("TxAddr_edgelist.csv")
classes = pd.read_csv("txs_classes.csv")

# IDs de transacciones
input_ids = set(addr_tx["txId"])
output_ids = set(tx_addr["txId"])
class_ids = set(classes["txId"])

print("\n===== COBERTURA DE TRANSACCIONES =====")

print("Transacciones con entradas:", len(input_ids))
print("Transacciones con salidas:", len(output_ids))
print("Transacciones etiquetadas:", len(class_ids))

print("Entradas y salidas:", len(input_ids & output_ids))
print("Solo entradas:", len(input_ids - output_ids))
print("Solo salidas:", len(output_ids - input_ids))

print("\n===== COBERTURA DE ETIQUETAS =====")

print("Con entradas:", len(class_ids & input_ids))
print("Con salidas:", len(class_ids & output_ids))
print("Con ambas:", len(class_ids & input_ids & output_ids))

# Número de direcciones por transacción
inputs_per_tx = addr_tx.groupby("txId")["input_address"].nunique()
outputs_per_tx = tx_addr.groupby("txId")["output_address"].nunique()

summary = pd.DataFrame({
    "num_inputs": inputs_per_tx,
    "num_outputs": outputs_per_tx
}).fillna(0)

summary = summary.join(
    classes.set_index("txId")["class"],
    how="left"
)

print("\n===== ESTADÍSTICAS DE PARTICIPANTES =====")
print(summary[["num_inputs", "num_outputs"]].describe())

print("\n===== PARTICIPANTES POR CLASE =====")
print(
    summary.groupby("class")[
        ["num_inputs", "num_outputs"]
    ].mean()
)

print("\n===== EJEMPLOS =====")
print(summary.head(10))

print("\nAUDITORÍA FINALIZADA")
