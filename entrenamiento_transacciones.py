
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib

from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    precision_recall_curve
)

from lightgbm import LGBMClassifier

# ============================================================
# 1. CONFIGURACIÓN
# ============================================================

BASE = Path(__file__).resolve().parent
OUT = BASE / "output" / "transaction_experiments"
FIGS = OUT / "figures"
MODELS = OUT / "models"

for folder in [OUT, FIGS, MODELS]:
    folder.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42

# ============================================================
# 2. CARGA DE DATOS
# ============================================================

print("\n" + "=" * 70)
print("1. CARGA DE DATOS")
print("=" * 70)

features = pd.read_csv(BASE / "txs_features.csv")
classes = pd.read_csv(BASE / "txs_classes.csv")

df = features.merge(
    classes,
    on="txId",
    how="inner",
    validate="one_to_one"
)

print("Dataset completo:", df.shape)
print("\nClases:")
print(df["class"].value_counts().sort_index())

# Excluir transacciones desconocidas
df = df[df["class"].isin([1, 2])].copy()

# Ilícita = 1; lícita = 0
df["y"] = (df["class"] == 1).astype(int)

print("\nDataset supervisado:", df.shape)
print("Ilícitas:", df["y"].sum())
print("Lícitas:", (df["y"] == 0).sum())
print("Prevalencia:", round(df["y"].mean(), 5))

# ============================================================
# 3. IDENTIFICAR FAMILIAS DE CARACTERÍSTICAS
# ============================================================

local_cols = [
    c for c in df.columns
    if c.startswith("Local_feature_")
]

aggregate_cols = [
    c for c in df.columns
    if c.startswith("Aggregate_feature_")
]

augmented_cols = [
    "in_txs_degree",
    "out_txs_degree",
    "total_BTC",
    "fees",
    "size",
    "num_input_addresses",
    "num_output_addresses",
    "in_BTC_min",
    "in_BTC_max",
    "in_BTC_mean",
    "in_BTC_median",
    "in_BTC_total",
    "out_BTC_min",
    "out_BTC_max",
    "out_BTC_mean",
    "out_BTC_median",
    "out_BTC_total"
]

for c in augmented_cols:
    if c not in df.columns:
        raise ValueError(f"Falta la característica: {c}")

feature_sets = {
    "T1_LOCAL": local_cols,
    "T2_AGGREGATE": aggregate_cols,
    "T3_AUGMENTED": augmented_cols,
    "T4_LOCAL_AUGMENTED": local_cols + augmented_cols,
    "T5_ALL": local_cols + aggregate_cols + augmented_cols
}

print("\n" + "=" * 70)
print("2. FAMILIAS")
print("=" * 70)

for name, cols in feature_sets.items():
    print(f"{name}: {len(cols)} características")

# ============================================================
# 4. LIMPIEZA
# ============================================================

all_features = sorted(set(
    c for cols in feature_sets.values() for c in cols
))

df[all_features] = df[all_features].replace(
    [np.inf, -np.inf], np.nan
)

# Convertir a numérico y rellenar nulos con mediana
for c in all_features:
    df[c] = pd.to_numeric(df[c], errors="coerce")
    df[c] = df[c].fillna(df[c].median())

# Eliminar columnas constantes
constant_cols = [
    c for c in all_features
    if df[c].nunique(dropna=False) <= 1
]

print("\nCaracterísticas constantes:", len(constant_cols))

for name in feature_sets:
    feature_sets[name] = [
        c for c in feature_sets[name]
        if c not in constant_cols
    ]

# ============================================================
# 5. SEPARACIÓN TEMPORAL
# ============================================================

train = df[df["Time step"].between(1, 30)].copy()
val = df[df["Time step"].between(31, 34)].copy()
test = df[df["Time step"].between(35, 49)].copy()

print("\n" + "=" * 70)
print("3. PARTICIONES TEMPORALES")
print("=" * 70)

for name, part in [
    ("TRAIN", train),
    ("VALIDATION", val),
    ("TEST", test)
]:
    print(
        f"{name}: {len(part)} | "
        f"Ilícitas: {part['y'].sum()} | "
        f"Lícitas: {(part['y'] == 0).sum()} | "
        f"Prevalencia: {part['y'].mean():.4f}"
    )

# ============================================================
# 6. MODELOS
# ============================================================

positive = int(train["y"].sum())
negative = int((train["y"] == 0).sum())
scale_pos_weight = negative / positive

def create_models():
    return {
        "LogisticRegression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(
                class_weight="balanced",
                max_iter=2000,
                random_state=RANDOM_STATE
            ))
        ]),

        "RandomForest": RandomForestClassifier(
            n_estimators=400,
            max_features="sqrt",
            min_samples_leaf=2,
            class_weight="balanced",
            n_jobs=-1,
            random_state=RANDOM_STATE
        ),

        "LightGBM": LGBMClassifier(
            objective="binary",
            n_estimators=600,
            learning_rate=0.03,
            num_leaves=31,
            max_depth=-1,
            scale_pos_weight=scale_pos_weight,
            colsample_bytree=0.8,
            subsample=0.8,
            reg_lambda=1.0,
            verbosity=-1,
            random_state=RANDOM_STATE,
            n_jobs=-1
        )
    }

# ============================================================
# 7. UMBRAL ÓPTIMO EN VALIDACIÓN
# ============================================================

def best_f1_threshold(y_true, probabilities):
    precision, recall, thresholds = precision_recall_curve(
        y_true, probabilities
    )

    f1 = (
        2 * precision[:-1] * recall[:-1] /
        (precision[:-1] + recall[:-1] + 1e-12)
    )

    idx = np.argmax(f1)
    return float(thresholds[idx])

# ============================================================
# 8. ENTRENAMIENTO Y EVALUACIÓN
# ============================================================

results = []
best_ap = -1
best_model = None
best_model_info = None

print("\n" + "=" * 70)
print("4. ENTRENAMIENTO")
print("=" * 70)

for family, cols in feature_sets.items():

    print(f"\n{'=' * 60}")
    print(f"FAMILIA: {family} ({len(cols)} features)")
    print("=" * 60)

    X_train = train[cols]
    y_train = train["y"]

    X_val = val[cols]
    y_val = val["y"]

    X_test = test[cols]
    y_test = test["y"]

    for model_name, model in create_models().items():

        print(f"\nEntrenando {model_name}...")

        model.fit(X_train, y_train)

        val_prob = model.predict_proba(X_val)[:, 1]
        test_prob = model.predict_proba(X_test)[:, 1]

        threshold = best_f1_threshold(y_val, val_prob)

        test_pred = (test_prob >= threshold).astype(int)

        ap = average_precision_score(y_test, test_prob)
        auc = roc_auc_score(y_test, test_prob)
        precision = precision_score(
            y_test, test_pred, zero_division=0
        )
        recall = recall_score(
            y_test, test_pred, zero_division=0
        )
        f1 = f1_score(
            y_test, test_pred, zero_division=0
        )

        result = {
            "family": family,
            "model": model_name,
            "n_features": len(cols),
            "threshold": threshold,
            "AP": ap,
            "ROC_AUC": auc,
            "Precision": precision,
            "Recall": recall,
            "F1": f1
        }

        results.append(result)

        print(
            f"AP={ap:.4f} | AUC={auc:.4f} | "
            f"P={precision:.4f} | R={recall:.4f} | "
            f"F1={f1:.4f} | threshold={threshold:.4f}"
        )

        if ap > best_ap:
            best_ap = ap
            best_model = model
            best_model_info = {
                **result,
                "features": cols
            }

            joblib.dump(
                model,
                MODELS / "best_transaction_model.joblib"
            )

            with open(
                MODELS / "best_transaction_features.txt",
                "w",
                encoding="utf-8"
            ) as f:
                f.write("\n".join(cols))

        # Guardar predicciones del mejor análisis por familia/modelo
        if model_name == "LightGBM":
            predictions = pd.DataFrame({
                "txId": test["txId"].values,
                "Time step": test["Time step"].values,
                "y_true": y_test.values,
                "probability": test_prob,
                "prediction": test_pred
            })

            predictions.to_csv(
                OUT / f"predictions_{family}.csv",
                index=False
            )

            if family == "T5_ALL":
                importance = pd.DataFrame({
                    "feature": cols,
                    "importance": model.feature_importances_
                }).sort_values("importance", ascending=False)

                importance.to_csv(
                    OUT / "feature_importance_all.csv",
                    index=False
                )

# ============================================================
# 9. GUARDAR RESULTADOS
# ============================================================

results_df = pd.DataFrame(results)
results_df = results_df.sort_values("AP", ascending=False)

results_df.to_csv(
    OUT / "model_comparison.csv",
    index=False
)

print("\n" + "=" * 70)
print("5. RESULTADOS FINALES")
print("=" * 70)

print(results_df.to_string(index=False))

print("\nMEJOR MODELO:")
print(best_model_info)

# ============================================================
# 10. MATRIZ DE CONFUSIÓN
# ============================================================

best_family = best_model_info["family"]
best_model_name = best_model_info["model"]
best_cols = best_model_info["features"]
best_threshold = best_model_info["threshold"]

# Recuperar el modelo ganador ya entrenado
# Se vuelve a entrenar para reconstruir sus predicciones
best_model.fit(train[best_cols], train["y"])

prob = best_model.predict_proba(test[best_cols])[:, 1]
pred = (prob >= best_threshold).astype(int)

cm = confusion_matrix(test["y"], pred)

fig, ax = plt.subplots(figsize=(6, 5))
im = ax.imshow(cm)

ax.set_title(
    f"Confusion Matrix - {best_family} / {best_model_name}"
)
ax.set_xlabel("Predicción")
ax.set_ylabel("Valor real")
ax.set_xticks([0, 1], ["Lícita", "Ilícita"])
ax.set_yticks([0, 1], ["Lícita", "Ilícita"])

for i in range(2):
    for j in range(2):
        ax.text(j, i, str(cm[i, j]), ha="center", va="center")

fig.colorbar(im)
fig.tight_layout()
fig.savefig(FIGS / "best_confusion_matrix.png", dpi=160)
plt.close(fig)

# ============================================================
# 11. AP POR TIMESTEP DEL MEJOR MODELO
# ============================================================

per_step = []

for step, part in test.assign(
    probability=prob
).groupby("Time step"):

    if part["y"].nunique() < 2:
        continue

    per_step.append({
        "Time step": step,
        "AP": average_precision_score(
            part["y"], part["probability"]
        ),
        "transactions": len(part),
        "illicit": int(part["y"].sum())
    })

per_step_df = pd.DataFrame(per_step)

per_step_df.to_csv(
    OUT / "ap_per_timestep.csv",
    index=False
)

fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(
    per_step_df["Time step"],
    per_step_df["AP"],
    marker="o"
)
ax.set_title("Average Precision per Timestep")
ax.set_xlabel("Time step")
ax.set_ylabel("Average Precision")
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(FIGS / "ap_per_timestep.png", dpi=160)
plt.close(fig)

# ============================================================
# 12. IMPORTANCIA DE VARIABLES
# ============================================================

importance_path = OUT / "feature_importance_all.csv"

if importance_path.exists():
    imp = pd.read_csv(importance_path).head(20)

    fig, ax = plt.subplots(figsize=(10, 7))
    ax.barh(
        imp["feature"][::-1],
        imp["importance"][::-1]
    )
    ax.set_title("Top 20 Feature Importances - T5_ALL LightGBM")
    ax.set_xlabel("Importance")
    fig.tight_layout()
    fig.savefig(FIGS / "top20_feature_importance.png", dpi=160)
    plt.close(fig)

print("\n" + "=" * 70)
print("EXPERIMENTO FINALIZADO")
print("=" * 70)
print("Resultados:", OUT)
print("Gráficas:", FIGS)
print("Mejor modelo:", MODELS / "best_transaction_model.joblib")
