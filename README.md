# Elliptic++: Graph-Based Detection of Illicit Bitcoin Wallets

**Graph Machine Learning · Bitcoin Blockchain Analytics · Financial Crime Detection · Explainable AI**

## 1. Overview

This project investigates the detection of illicit Bitcoin wallets using machine learning and graph-based analysis.

The main objective is to identify structural, behavioral and transactional patterns that distinguish illicit wallets from legitimate ones, going beyond conventional classification metrics to understand **why certain wallets exhibit suspicious behavior**.

Rather than relying exclusively on individual wallet characteristics, the project explores how the relationships between wallets and the properties of their neighboring nodes can provide additional information for illicit activity detection.

The research uses the **Elliptic++ dataset**, combining wallet-level features, transaction-related information and address-to-address connections.

## 2. Research Questions

The project focuses on the following questions:

1. Which wallet-level behavioral characteristics are most informative for illicit wallet detection?
2. Does graph topology improve classification performance compared with traditional tabular features?
3. How informative are the characteristics of neighboring wallets?
4. Which features provide the greatest predictive contribution?
5. What patterns explain false positives and false negatives?
6. What are the limitations of retrospective graph-based classification for financial crime detection?

## 3. Dataset

The project uses the Elliptic++ Bitcoin transaction dataset.

### Wallet-level data

| Dataset                 | Description                                  |
| ----------------------- | -------------------------------------------- |
| `wallets_features.csv`  | Wallet behavioral and transactional features |
| `wallets_classes.csv`   | Wallet labels                                |
| `AddrAddr_edgelist.csv` | Connections between Bitcoin addresses        |

The dataset contains:

- **822,942** unique wallets.
- **1,268,260** original wallet-feature records.
- **2,868,964** original address-to-address edge records.
- **49** temporal timesteps.

### Classification labels

| Class | Meaning | Wallets |
| ----- | ------- | ------: |
| 1     | Illicit |  14,266 |
| 2     | Licit   | 251,088 |
| 3     | Unknown | 557,588 |

For supervised binary classification, unknown labels (class 3) are excluded.

The resulting classification dataset contains **265,354 labeled wallets**, with an illicit-wallet prevalence of approximately 5.38%.

## 4. Methodology

The research follows a structured experimental pipeline.

### 4.1 Data auditing and preprocessing

Initial data analysis includes:

- Dataset dimensions and schema inspection.
- Duplicate detection and removal.
- Wallet identifier normalization.
- Label distribution analysis.
- Temporal metadata extraction.
- Graph construction and structural auditing.
- Self-loop removal and edge deduplication.

The graph is represented through address-to-address connections.

Both directed and undirected graph representations are constructed to derive structural information.

### 4.2 Feature engineering

Fourteen engineered features are calculated to capture additional behavioral patterns.

Examples include:

- Average BTC transacted per transaction.
- Fees per transaction.
- Transactions per observed timestep.
- Lifetime per transaction.
- Balance ratio.
- Receiving and sending concentration.
- Number of partners per transaction.
- Repeated-partner share.
- Receiving spread.

These features complement the original wallet-level variables.

### 4.3 Graph feature extraction

Graph-derived features are divided into two main families.

**Graph structure**

- In-degree and out-degree.
- Undirected degree.
- Reciprocal degree.
- Reciprocal share.
- Repeated connection ratio.
- Sender and receiver proportions.
- Sender-only and receiver-only indicators.

**Neighbor characteristics**

Aggregated characteristics of neighboring wallets, including:

- Mean, standard deviation and maximum transaction activity.
- Mean, standard deviation and maximum BTC transacted.
- Wallet lifetime statistics.
- Temporal activity statistics.
- Fee-related statistics.
- Neighbor degree statistics.

These variables aim to capture the local structural and behavioral environment of each wallet.

### 4.4 Temporal evaluation

The current experimental setup uses the first observed timestep of each wallet to assign it to a partition.

| Partition  | Timesteps |
| ---------- | --------- |
| Training   | 1–30      |
| Validation | 31–34     |
| Test       | 35–49     |

An additional expanding-window evaluation uses four temporal validation cuts:

| Fold | Training | Evaluation |
| ---- | -------- | ---------- |
| 1    | ≤18      | 19–22      |
| 2    | ≤22      | 23–26      |
| 3    | ≤26      | 27–30      |
| 4    | ≤30      | 31–34      |

**Important:** The current wallet features are lifetime aggregates, and the address-to-address graph does not contain edge timestamps. Consequently, this evaluation is retrospective and does not establish genuine early detection or prevent all future-information leakage.

### 4.5 Experimental feature families

The following feature configurations are compared:

| Experiment | Feature family    |
| ---------- | ----------------- |
| 01         | Activity          |
| 02         | Temporal          |
| 03         | Graph structure   |
| 04         | Graph neighbors   |
| 05         | Engineered        |
| 06         | Raw + engineered  |
| 07         | Graph             |
| 08         | All features      |
| 09         | Selected features |

### 4.6 Feature selection

Feature selection combines:

1. Permutation importance using Average Precision.
2. Spearman correlation analysis.
3. Hierarchical clustering to identify redundant variables.
4. Selection of representative features.
5. Evaluation of different feature-set sizes using temporal validation.

The purpose is to retain informative variables while reducing redundancy and model complexity.

### 4.7 Model comparison

Three supervised learning algorithms are evaluated:

- LightGBM
- Random Forest
- Logistic Regression

The principal evaluation metric is **Average Precision (AP)** due to the substantial class imbalance.

Additional metrics include:

- ROC-AUC
- Precision
- Recall
- F1-score

The final classification threshold is selected using validation data.

## 5. Current Experimental Results

The following results correspond to the current completed training run.

### 5.1 Feature-family comparison

Mean Average Precision across the four temporal validation folds:

| Feature family   |    Mean AP |
| ---------------- | ---------: |
| Graph            | **0.8863** |
| All features     |     0.8794 |
| Graph neighbors  |     0.7906 |
| Graph structure  |     0.6315 |
| Activity         |     0.5527 |
| Raw + engineered |     0.5254 |
| Engineered       |     0.5204 |
| Temporal         |     0.4042 |

These results suggest that graph-derived information provides substantial predictive value, particularly information describing neighboring wallets.

### 5.2 Model comparison

Best configurations by model and feature family:

| Feature set | Model         |    Mean AP |
| ----------- | ------------- | ---------: |
| Selected    | LightGBM      | **0.9009** |
| All graph   | LightGBM      |     0.8863 |
| All         | LightGBM      |     0.8794 |
| Selected    | Random Forest |     0.8559 |
| All graph   | Random Forest |     0.8546 |
| All         | Random Forest |     0.8286 |

The selected LightGBM configuration provides the highest mean AP in the current validation experiments.

### 5.3 Selected features

The final feature-selection experiment retained nine variables:

1. `g_nb_mean_log_deg`
2. `g_nb_max_log_total_txs`
3. `eng_partners_per_tx`
4. `eng_recv_spread`
5. `g_nb_mean_log_fees_as_share_mean`
6. `g_nb_max_log_btc_transacted_total`
7. `g_nb_mean_log_total_txs`
8. `g_raw_out_degree`
9. `g_nb_max_log_lifetime_in_blocks`

The selected variables are predominantly graph-neighbor characteristics, with additional behavioral and structural information.

### 5.4 Final test evaluation

**Selected LightGBM — 9 features**

| Metric                   | Test result |
| ------------------------ | ----------: |
| Average Precision        |  **0.6021** |
| ROC-AUC                  |  **0.9031** |
| Precision                |      0.6965 |
| Recall                   |      0.4590 |
| F1-score                 |      0.5533 |
| Classification threshold |      0.9235 |

The test set contains 92,451 labeled wallets.

The model identifies a meaningful proportion of illicit wallets while maintaining a relatively high precision. However, the recall indicates that many illicit wallets remain undetected.

These results should be interpreted as retrospective classification performance, not as evidence of prospective detection capability.

## 6. Error Analysis

The current test evaluation produced:

| Prediction outcome      | Wallets |
| ----------------------- | ------: |
| Correct classifications |  88,828 |
| False negatives         |   2,645 |
| False positives         |     978 |

Further investigation will examine:

- Characteristics shared by false-negative wallets.
- Behavioral patterns associated with false positives.
- Differences between detected and undetected illicit wallets.
- The relationship between graph structure and classification errors.
- Performance variation across temporal timesteps.

The objective is to move beyond predictive performance and develop an interpretable forensic analysis.

## 7. Limitations

Several limitations must be considered.

**Retrospective feature construction**

Wallet-level characteristics are aggregated across their observed lifetime. Some information may therefore originate after a wallet's first observed timestep.

**Untimestamped graph edges**

The address-to-address edge list does not provide sufficient temporal information to reconstruct the graph as it existed at a particular historical point.

**Class imbalance**

Illicit wallets represent a small fraction of labeled observations, making accuracy an unsuitable standalone evaluation metric.

**Label propagation and graph homophily**

Strong similarities between connected wallets may partly reflect the dataset's labeling and transaction-construction process. Graph relationships must therefore be interpreted carefully and should not automatically be treated as evidence of illicit coordination.

**Generalization**

Performance on this dataset does not establish equivalent performance on other blockchain datasets, periods or real-world financial crime investigations.

## 8. Project Structure

The current working directory is organized around preprocessing, experiments and generated outputs.

```text
proyecto_ac_btc_final/
│
├── wallets_features.csv
├── wallets_classes.csv
├── AddrAddr_edgelist.csv
│
├── prep.py
├── entrenamiento_completo.py
│
├── output/
│   ├── addresses.parquet
│   ├── graph_features.parquet
│   ├── directed_edges.npy
│   ├── undirected_edges.npy
│   ├── graph_audit.json
│   └── models/
│
└── README.md
```

Additional experiment outputs, plots and evaluation reports are generated during execution.

## 9. Reproducibility

The main workflow is executed locally using Python.

```bash
# Install dependencies
pip install pandas numpy scipy scikit-learn lightgbm \
            matplotlib seaborn pyarrow joblib

# Generate processed datasets and graph features
python prep.py

# Run the complete experimental pipeline
python entrenamiento_completo.py
```

The exact dependency versions and hardware configuration should be recorded in the final reproducibility report.

## 10. Future Work

The next research stages focus on improving the forensic and methodological rigor of the project.

- [ ] Investigate false positives and false negatives.
- [ ] Explain the contribution of the nine selected features.
- [ ] Analyze illicit-wallet structural and behavioral patterns.
- [ ] Examine performance across individual timesteps.
- [ ] Investigate the stability of graph-based predictive signals.
- [ ] Inspect transaction-level data to assess whether a genuinely temporal reconstruction is possible.
- [ ] Evaluate graph models such as GraphSAGE or heterogeneous GNNs if supported by the available data and project scope.
- [ ] Improve the reproducibility documentation and save all experiment artifacts.

## 11. Conclusion

The current experiments indicate that graph-derived features, particularly aggregated characteristics of neighboring wallets, provide substantial predictive information for illicit Bitcoin wallet classification.

The selected LightGBM model achieves an Average Precision of 0.6021 on the held-out test partition, with nine selected features.

However, predictive performance alone is insufficient for financial forensics. The central objective of the ongoing research is to understand the structural and behavioral mechanisms behind these predictions, identify model failure patterns and critically assess the limitations of the available data.

**The ultimate goal is not only to predict which wallets are suspicious, but to understand why.**

---

_Academic research project — Data Engineering, UAB (2026–2027)._  
_Dataset: Elliptic++._
