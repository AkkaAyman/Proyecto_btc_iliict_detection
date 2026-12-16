
# ============================================================
# ELLIPTIC++ | PREPROCESSING + GRAPH FEATURE ENGINEERING
# ============================================================
# Inputs:
#   wallets_features.csv
#   wallets_classes.csv
#   AddrAddr_edgelist.csv
#
# Outputs:
#   output/addresses.parquet
#   output/graph_features.parquet
#   output/directed_edges.npy
#   output/undirected_edges.npy
#   output/graph_audit.json
#
# IMPORTANT:
# AddrAddr_edgelist.csv has no timestamps.
# Graph features are retrospective, not time-valid snapshots.
# ============================================================

from pathlib import Path
from collections import Counter
import json
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ============================================================
# 1. CONFIGURATION
# ============================================================

DATA_DIR = Path(".")
OUT_DIR = Path("output")
OUT_DIR.mkdir(exist_ok=True)

FEATURES_FILE = DATA_DIR / "wallets_features.csv"
CLASSES_FILE = DATA_DIR / "wallets_classes.csv"
EDGES_FILE = DATA_DIR / "AddrAddr_edgelist.csv"

# Variables used to summarize wallet neighbors.
NEIGHBOR_VARIABLES = [
    "total_txs",
    "btc_transacted_total",
    "lifetime_in_blocks",
    "num_timesteps_appeared_in",
    "fees_as_share_mean",
]

# ============================================================
# 2. LOAD DATA
# ============================================================

print("=" * 65)
print("1. LOADING DATA")
print("=" * 65)

features = pd.read_csv(FEATURES_FILE)
classes = pd.read_csv(CLASSES_FILE)
edges = pd.read_csv(EDGES_FILE)

print("Features:", features.shape)
print("Classes:", classes.shape)
print("Edges:", edges.shape)

required = {
    "features": {"address", "Time step"},
    "classes": {"address", "class"},
    "edges": {"input_address", "output_address"},
}

for name, columns in required.items():
    df = {
        "features": features,
        "classes": classes,
        "edges": edges,
    }[name]

    missing = columns - set(df.columns)
    if missing:
        raise ValueError(f"{name}: missing columns {missing}")

# Normalize IDs to a common representation.
for df in (features, classes):
    df["address"] = df["address"].astype(str)

edges["input_address"] = edges["input_address"].astype(str)
edges["output_address"] = edges["output_address"].astype(str)

# ============================================================
# 3. CLEAN AND CONSOLIDATE WALLET FEATURES
# ============================================================

print("\n" + "=" * 65)
print("2. WALLET PREPROCESSING")
print("=" * 65)

original_feature_rows = len(features)

# Remove exact duplicate rows.
features = features.drop_duplicates().copy()

exact_duplicates_removed = original_feature_rows - len(features)

# Sort chronologically before consolidating each wallet.
features = features.sort_values(
    ["address", "Time step"]
).reset_index(drop=True)

# One record per wallet: first observed timestep, last timestep,
# and number of distinct timesteps in which it appears.
steps = (
    features.groupby("address", sort=False)["Time step"]
    .agg(
        first_step="min",
        last_step="max",
        n_steps="nunique",
        n_feature_rows="size",
    )
)

# Keep one feature profile per wallet.
# We have previously checked that the feature values are invariant
# across timesteps for each wallet.
wallet_features = (
    features
    .drop(columns=["Time step"])
    .groupby("address", sort=False)
    .first()
)

# Attach temporal metadata.
addresses = wallet_features.join(steps, how="left")

# ============================================================
# 4. VALIDATE AND JOIN LABELS
# ============================================================

print("\n" + "=" * 65)
print("3. LABEL VALIDATION")
print("=" * 65)

duplicate_class_ids = int(classes["address"].duplicated().sum())

if duplicate_class_ids > 0:
    raise ValueError(
        f"Found {duplicate_class_ids} duplicated wallet IDs in classes."
    )

labels = classes.set_index("address")["class"]

addresses = addresses.join(
    labels.rename("class"),
    how="left",
    validate="one_to_one",
)

if addresses["class"].isna().any():
    raise ValueError("Some wallets have no class label.")

addresses["class"] = pd.to_numeric(
    addresses["class"], errors="raise"
).astype("int8")

print("Wallets:", len(addresses))
print("Unique labels:", addresses["class"].value_counts().to_dict())
print("Exact feature duplicates removed:", exact_duplicates_removed)
print("Wallets appearing in multiple timesteps:",
      int((addresses["n_steps"] > 1).sum()))

# Stable mapping: wallet ID -> integer node ID.
addresses = addresses.reset_index()
addresses = addresses.rename(columns={"index": "address"})

addresses = addresses.sort_values("address").reset_index(drop=True)

node_ids = addresses["address"].to_numpy()
node_to_idx = pd.Index(node_ids)

N = len(addresses)

# ============================================================
# 5. MAP THE DIRECTED EDGE LIST
# ============================================================

print("\n" + "=" * 65)
print("4. DIRECTED GRAPH CONSTRUCTION")
print("=" * 65)

src = node_to_idx.get_indexer(edges["input_address"])
dst = node_to_idx.get_indexer(edges["output_address"])

mapped = (src >= 0) & (dst >= 0)

unmapped_edges = int((~mapped).sum())

src = src[mapped].astype(np.int32)
dst = dst[mapped].astype(np.int32)

# Keep original mapped edges for multiplicity analysis.
raw_edge_count = len(src)

self_loop_mask = src == dst
self_loop_rows = int(self_loop_mask.sum())

# Remove self-loops from conventional graph calculations.
src_no_self = src[~self_loop_mask]
dst_no_self = dst[~self_loop_mask]

# Unique directed pairs.
directed_pairs = np.unique(
    np.column_stack([src_no_self, dst_no_self]),
    axis=0,
).astype(np.int32)

# Unique undirected pairs:
# Sort each pair so (u,v) and (v,u) become identical,
# then remove duplicates.
undirected_unique = np.unique(
    np.sort(directed_pairs, axis=1),
    axis=0,
).astype(np.int32)

# Symmetric edge list for undirected neighborhood aggregation.
undirected_edges = np.vstack([
    undirected_unique,
    undirected_unique[:, ::-1],
]).astype(np.int32)

print("Mapped original edges:", raw_edge_count)
print("Unmapped edges:", unmapped_edges)
print("Self-loop rows:", self_loop_rows)
print("Directed unique edges:", len(directed_pairs))
print("Unique undirected pairs:", len(undirected_unique))
print("Symmetric undirected arcs:", len(undirected_edges))

# ============================================================
# 6. GRAPH DEGREE FEATURES
# ============================================================

print("\n" + "=" * 65)
print("5. NODE-LEVEL GRAPH FEATURES")
print("=" * 65)

# Raw degree counts include repeated edge observations.
raw_out_degree = np.bincount(src_no_self, minlength=N)
raw_in_degree = np.bincount(dst_no_self, minlength=N)

# Unique directed degree counts each directed pair once.
unique_out_degree = np.bincount(
    directed_pairs[:, 0], minlength=N
)
unique_in_degree = np.bincount(
    directed_pairs[:, 1], minlength=N
)

# Undirected degree counts unique neighbors.
undirected_degree = np.bincount(
    undirected_edges[:, 0], minlength=N
)

graph = pd.DataFrame({
    "g_raw_out_degree": raw_out_degree,
    "g_raw_in_degree": raw_in_degree,
    "g_out_degree": unique_out_degree,
    "g_in_degree": unique_in_degree,
    "g_degree": unique_out_degree + unique_in_degree,
    "g_undirected_degree": undirected_degree,
})

# Repeated-edge ratio:
# excess raw observations relative to unique directed connections.
raw_total_degree = raw_out_degree + raw_in_degree
unique_total_degree = unique_out_degree + unique_in_degree

graph["g_repeat_ratio"] = np.divide(
    raw_total_degree - unique_total_degree,
    np.maximum(raw_total_degree, 1),
)

graph["g_out_share"] = np.divide(
    unique_out_degree,
    np.maximum(unique_out_degree + unique_in_degree, 1),
)

# ============================================================
# 7. RECIPROCAL CONNECTIONS
# ============================================================

print("\n" + "=" * 65)
print("6. RECIPROCITY")
print("=" * 65)

# Encode each directed pair as one integer.
# This allows fast lookup of reverse edges.
pair_keys = (
    directed_pairs[:, 0].astype(np.int64) * N
    + directed_pairs[:, 1].astype(np.int64)
)

reverse_keys = (
    directed_pairs[:, 1].astype(np.int64) * N
    + directed_pairs[:, 0].astype(np.int64)
)

sorted_keys = np.sort(pair_keys)

positions = np.searchsorted(sorted_keys, reverse_keys)

reciprocal = (
    (positions < len(sorted_keys))
    & (sorted_keys[np.minimum(positions, len(sorted_keys) - 1)]
       == reverse_keys)
)

reciprocal_edges = directed_pairs[reciprocal]

reciprocal_degree = np.bincount(
    reciprocal_edges[:, 0], minlength=N
)

graph["g_reciprocal_degree"] = reciprocal_degree

graph["g_reciprocal_share"] = np.divide(
    reciprocal_degree,
    np.maximum(unique_out_degree, 1),
)

print("Directed edges with reverse connection:",
      int(reciprocal.sum()))
print("Reciprocal undirected pairs:",
      int(reciprocal.sum() // 2))

# ============================================================
# 8. NEIGHBOR AGGREGATION
# ============================================================

print("\n" + "=" * 65)
print("7. NEIGHBOR FEATURES")
print("=" * 65)

neighbor_variables = [
    col for col in NEIGHBOR_VARIABLES
    if col in addresses.columns
]

print("Variables used:", neighbor_variables)

# Each undirected arc represents one neighbor relationship.
neighbor_target = undirected_edges[:, 0]
neighbor_source = undirected_edges[:, 1]

for col in neighbor_variables:

    values = pd.to_numeric(
        addresses[col], errors="coerce"
    ).to_numpy(dtype=np.float64, copy=True)


    values[~np.isfinite(values)] = np.nan
    values = np.maximum(values, 0)

    log_values = np.log1p(values)

    neighbor_values = log_values[neighbor_source]
    valid = np.isfinite(neighbor_values)

    # Number of valid neighbors per target wallet.
    counts = np.bincount(
        neighbor_target[valid],
        minlength=N,
    )

    # Mean.
    sums = np.bincount(
        neighbor_target[valid],
        weights=neighbor_values[valid],
        minlength=N,
    )

    means = np.divide(
        sums,
        np.maximum(counts, 1),
    )

    # Standard deviation.
    sums_sq = np.bincount(
        neighbor_target[valid],
        weights=neighbor_values[valid] ** 2,
        minlength=N,
    )

    means_sq = np.divide(
        sums_sq,
        np.maximum(counts, 1),
    )

    stds = np.sqrt(
        np.maximum(means_sq - means ** 2, 0)
    )

    # Maximum.
    maxima = np.full(N, -np.inf, dtype=np.float64)

    np.maximum.at(
        maxima,
        neighbor_target[valid],
        neighbor_values[valid],
    )

    # No valid neighbors: undefined statistics.
    means[counts == 0] = np.nan
    stds[counts == 0] = np.nan
    maxima[counts == 0] = np.nan

    graph[f"g_nb_mean_log_{col}"] = means
    graph[f"g_nb_std_log_{col}"] = stds
    graph[f"g_nb_max_log_{col}"] = maxima


# ------------------------------------------------------------
# Neighbor degree statistics
# ------------------------------------------------------------

neighbor_degrees = np.log1p(
    undirected_degree[neighbor_source]
)

degree_counts = np.bincount(
    neighbor_target,
    minlength=N,
)

degree_sums = np.bincount(
    neighbor_target,
    weights=neighbor_degrees,
    minlength=N,
)

degree_means = np.divide(
    degree_sums,
    np.maximum(degree_counts, 1),
)

degree_sums_sq = np.bincount(
    neighbor_target,
    weights=neighbor_degrees ** 2,
    minlength=N,
)

degree_means_sq = np.divide(
    degree_sums_sq,
    np.maximum(degree_counts, 1),
)

degree_stds = np.sqrt(
    np.maximum(
        degree_means_sq - degree_means ** 2,
        0,
    )
)

degree_max = np.full(N, -np.inf, dtype=np.float64)

np.maximum.at(
    degree_max,
    neighbor_target,
    neighbor_degrees,
)

# Handle wallets without neighbors.
degree_means[degree_counts == 0] = np.nan
degree_stds[degree_counts == 0] = np.nan
degree_max[degree_counts == 0] = np.nan

graph["g_nb_mean_log_deg"] = degree_means
graph["g_nb_std_log_deg"] = degree_stds
graph["g_nb_max_log_deg"] = degree_max

print("Neighbor aggregation completed.")
print("Maximum features calculated:", len(neighbor_variables) + 1)


print("\n" + "=" * 65)
print("8. WALLET ACTIVITY FEATURES")
print("=" * 65)

sender_col = "num_txs_as_sender"
receiver_col = "num_txs_as receiver"

if sender_col in addresses.columns and receiver_col in addresses.columns:

    sender = pd.to_numeric(
        addresses[sender_col], errors="coerce"
    ).fillna(0).to_numpy()

    receiver = pd.to_numeric(
        addresses[receiver_col], errors="coerce"
    ).fillna(0).to_numpy()

    total = sender + receiver

    graph["g_sender_share"] = np.divide(
        sender,
        np.maximum(total, 1),
    )

    graph["g_receiver_share"] = np.divide(
        receiver,
        np.maximum(total, 1),
    )

    graph["g_is_sender_only"] = (
        (sender > 0) & (receiver == 0)
    ).astype("int8")

    graph["g_is_receiver_only"] = (
        (receiver > 0) & (sender == 0)
    ).astype("int8")

    graph["g_is_single_tx"] = (
        total == 1
    ).astype("int8")

# ============================================================
# 10. SAVE OUTPUTS
# ============================================================

print("\n" + "=" * 65)
print("9. SAVING OUTPUTS")
print("=" * 65)

# Keep original wallet attributes, labels and temporal metadata.
addresses.to_parquet(
    OUT_DIR / "addresses.parquet",
    index=False,
)

graph.insert(0, "address", node_ids)

graph.to_parquet(
    OUT_DIR / "graph_features.parquet",
    index=False,
)

np.save(
    OUT_DIR / "directed_edges.npy",
    directed_pairs,
)

np.save(
    OUT_DIR / "undirected_edges.npy",
    undirected_edges,
)

# ============================================================
# 11. AUDIT REPORT
# ============================================================

label_counts = (
    addresses["class"]
    .value_counts()
    .sort_index()
    .to_dict()
)

audit = {
    "wallets": int(N),
    "original_feature_rows": int(original_feature_rows),
    "feature_rows_after_exact_deduplication": int(len(features)),
    "exact_feature_duplicates_removed": int(exact_duplicates_removed),
    "wallets_in_multiple_timesteps": int(
        (addresses["n_steps"] > 1).sum()
    ),
    "timestep_min": int(addresses["first_step"].min()),
    "timestep_max": int(addresses["last_step"].max()),
    "label_counts": {
        str(k): int(v) for k, v in label_counts.items()
    },
    "original_edge_rows": int(len(edges)),
    "mapped_edge_rows": int(raw_edge_count),
    "unmapped_edge_rows": int(unmapped_edges),
    "self_loop_rows": int(self_loop_rows),
    "directed_unique_edges_without_self_loops": int(
        len(directed_pairs)
    ),
    "unique_undirected_pairs": int(len(undirected_unique)),
    "reciprocal_directed_edges": int(reciprocal.sum()),
    "reciprocal_undirected_pairs": int(reciprocal.sum() // 2),
    "graph_features": list(graph.columns),
    "temporal_warning": (
        "Address-address graph has no timestamps. "
        "Graph features are retrospective."
    ),
}

with open(OUT_DIR / "graph_audit.json", "w", encoding="utf-8") as f:
    json.dump(audit, f, indent=4, ensure_ascii=False)

print("\n" + "=" * 65)
print("PREPROCESSING COMPLETED")
print("=" * 65)

print("Wallet table:", addresses.shape)
print("Graph feature table:", graph.shape)
print("Directed edges:", directed_pairs.shape)
print("Undirected arcs:", undirected_edges.shape)

print("\nFiles saved in:", OUT_DIR.resolve())
print("\nAudit report:")
print(json.dumps(audit, indent=2, ensure_ascii=False))
