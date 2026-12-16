# Illicit Bitcoin Wallet Detection with Graph Machine Learning

**Computational Learning Project · UAB · 2026–2027**

## 1. Overview

This project investigates the detection of illicit Bitcoin wallets using machine learning and graph-based analysis, leveraging the **Elliptic++ dataset**.

The main objective is to determine whether illicit wallets exhibit distinguishable behavioral and structural patterns, and to evaluate how much graph information improves the detection of illicit activity compared with traditional feature-based machine learning models.

Rather than focusing exclusively on predictive performance, the project also investigates the reasons behind model predictions and the underlying relationships between illicit and licit wallets.

Our research combines:

- Exploratory Data Analysis (EDA).
- Behavioral feature analysis.
- Graph structure and homophily analysis.
- Supervised machine learning.
- Graph feature engineering.
- Model evaluation and comparison.
- Explainable AI and forensic interpretation.

## 2. Research Questions

The project is structured around the following research questions:

**RQ1 — Behavioral differences**

Do illicit wallets exhibit different behavioral characteristics from licit wallets?

**RQ2 — Graph structure and homophily**

Do illicit wallets tend to interact with other illicit wallets more frequently than licit wallets?

**RQ3 — Predictive performance**

Which supervised machine learning models are more effective at identifying illicit wallets under an imbalanced classification setting?

**RQ4 — Contribution of graph information**

Does incorporating structural information from the Bitcoin transaction network improve predictive performance compared with using wallet attributes alone?

**RQ5 — Explainability and forensic interpretation**

Which characteristics and structural patterns explain the model's predictions, and what can they tell us about illicit wallet behavior?

## 3. Dataset

### Elliptic++

The project uses the Elliptic++ dataset, specifically the Actors component, which represents Bitcoin addresses (wallets) and their relationships.

The main datasets used are:

| File                    | Description                             |
| ----------------------- | --------------------------------------- |
| `wallets_features.csv`  | Wallet behavioral and temporal features |
| `wallets_classes.csv`   | Wallet labels                           |
| `AddrAddr_edgelist.csv` | Relationships between Bitcoin addresses |
| `AddrTx_edgelist.csv`   | Address-to-transaction relationships    |
| `TxAddr_edgelist.csv`   | Transaction-to-address relationships    |
| `txs_features.csv`      | Transaction-level features              |
| `txs_classes.csv`       | Transaction labels                      |
| `txs_edgelist.csv`      | Transaction relationships               |

The current experimental focus is on wallet-level classification using `wallets_features.csv`, `wallets_classes.csv` and `AddrAddr_edgelist.csv`.

### Dataset labels

The wallet labels are:

| Label | Meaning |
| ----- | ------- |
| 1     | Illicit |
| 2     | Licit   |
| 3     | Unknown |

Unknown labels are excluded from supervised classification experiments.

### Initial data audit

The initial dataset audit identified:

- 1,268,260 wallet feature observations.
- 822,942 distinct wallet addresses.
- 49 temporal steps.
- 56 original behavioral features.
- 347,569 exactly duplicated feature profiles.

Duplicated profiles are not automatically considered redundant observations, since they may represent repeated temporal snapshots. Their treatment must take the address and temporal information into account.

The original class distribution was:

| Class   | Number of observations |
| ------- | ---------------------: |
| Illicit |                 14,266 |
| Licit   |                251,088 |
| Unknown |                557,588 |

The dataset presents a substantial class imbalance, which makes accuracy insufficient as the primary evaluation metric.

## 4. Data Preparation and Experimental Protocol

### Data preparation

The preprocessing pipeline focuses on:

1. Auditing the original datasets.
2. Identifying unique wallet addresses.
3. Joining wallet features with their corresponding labels.
4. Separating illicit, licit and unknown wallets.
5. Preparing behavioral and engineered features.
6. Constructing wallet relationships from the address-to-address edge list.
7. Preparing temporal training, validation and test subsets.

The current supervised dataset contains **265,354 labeled wallets**.

### Temporal split

To evaluate generalization across time, the experimental protocol uses a chronological split:

| Subset     | Temporal steps | Labeled wallets |
| ---------- | -------------- | --------------: |
| Training   | 1–30           |         155,130 |
| Validation | 31–34          |          17,773 |
| Test       | 35–49          |          92,451 |
| **Total**  | **1–49**       |     **265,354** |

The test set is reserved for final evaluation.

A temporal validation strategy is also considered through forward-chaining splits to study model stability across different periods.

### Evaluation metrics

Given the class imbalance, the main evaluation metrics are:

- Average Precision (AP / PR-AUC).
- ROC-AUC.
- Precision.
- Recall.
- F1-score.
- Confusion matrix.

Average Precision is particularly relevant because identifying illicit wallets is a minority-class detection problem.

## 5. Experiments and Current Findings

### Experiment 1 — Behavioral Feature Analysis

**Research question:** Do illicit and licit wallets exhibit distinguishable behavioral characteristics?

The initial experiments compare models trained with different feature configurations.

Three configurations have been evaluated:

- RAW: original wallet features.
- ENGINEERED: engineered behavioral features.
- RAW + ENGINEERED: combination of both.

Preliminary results:

| Feature configuration |         AP |    ROC-AUC |
| --------------------- | ---------: | ---------: |
| RAW                   |     0.2498 |     0.8183 |
| ENGINEERED            |     0.1534 |     0.7514 |
| RAW + ENGINEERED      | **0.2762** | **0.8241** |

The combination of original and engineered features achieved the strongest preliminary performance among these configurations.

This suggests that engineered features may provide complementary information, although their contribution must be evaluated through more controlled ablation experiments.

The best preliminary Precision, Recall and F1 values obtained were:

- Precision: 0.2981
- Recall: 0.4361
- F1-score: 0.3541

These results are preliminary and should be interpreted alongside the final model configuration and evaluation protocol.

### Experiment 2 — Graph Homophily Analysis

**Research question:** Are illicit wallets more likely to connect to other illicit wallets?

To investigate this, an undirected wallet graph was constructed from `AddrAddr_edgelist.csv`.

Each wallet is represented as a node, while address-to-address relationships represent edges.

The analysis:

1. Uses unique undirected edges.
2. Excludes unknown labels from the labeled-neighbor analysis.
3. Counts the known neighbors of each wallet.
4. Calculates the proportion of illicit neighbors for each wallet.

The individual wallet-level measure is:

\[
H(v)=\frac{\text{Illicit neighbors of }v}
{\text{Known labeled neighbors of }v}
\]

Preliminary results:

| Wallet class | Mean illicit-neighbor rate | Standard deviation |
| ------------ | -------------------------: | -----------------: |
| Illicit (1)  |                     0.8789 |             0.2677 |
| Licit (2)    |                     0.0044 |             0.0483 |

Additional graph statistics:

- Unique undirected edges: 1,089,540.
- Wallets with known labeled neighbors: 248,094.
- Overall observed homophily: 0.99126.
- Mean known degree of illicit wallets: 2.83.
- Mean known degree of licit wallets: 8.52.

These results indicate a strong association between wallet labels and the labels of their connected neighbors.

**Important limitation:** This is a retrospective analysis using the available labeled graph. It does not establish that the same information would be available when making an early prediction. Unknown labels are excluded, and the graph does not incorporate temporal edge availability in this experiment.

Therefore, the results should not be interpreted as evidence of early detection or as proof of criminal activity.

### Experiment 3 — Supervised Model Comparison

**Research question:** Which machine learning algorithms are most effective at detecting illicit wallets?

The project investigates supervised classification models, including:

- Random Forest.
- XGBoost.

The objective is to compare their ability to identify illicit wallets under the same temporal evaluation protocol.

The comparison focuses on:

- Average Precision.
- ROC-AUC.
- Precision and Recall.
- F1-score.
- Confusion matrices.

A complete training and comparison script is currently being executed.

**Status:** Final results from the current Random Forest and XGBoost experiments are pending.

### Experiment 4 — Graph Feature Engineering

**Research question:** Does incorporating graph-derived information improve illicit wallet detection?

This experiment investigates whether structural characteristics provide information that is not captured by the original wallet features.

The intended comparison is:

- Original behavioral features.
- Original behavioral features + engineered graph features.

The objective is to isolate the contribution of graph information through controlled model comparisons.

Graph-derived information must be constructed without introducing target leakage or using information from future observations.

**Status:** Graph analysis and feature engineering are in progress. A systematic ablation study remains pending.

### Experiment 5 — Explainability and Forensic Analysis

**Research question:** Why does a model classify a wallet as illicit?

Predictive performance alone does not explain the underlying behavior of the wallets.

The next stage will investigate:

- Feature importance.
- SHAP-based explanations, if available.
- False positives and false negatives.
- Behavioral patterns associated with model predictions.
- The relationship between wallet-level characteristics and graph structure.

The ultimate goal is to move beyond identifying suspicious wallets and understand which patterns contribute to their classification.

**Status:** Further explainability and forensic experiments are pending.

## 6. Current Project Status

| Component                          | Status      |
| ---------------------------------- | ----------- |
| Dataset audit                      | Completed   |
| Label analysis                     | Completed   |
| Data preparation                   | Advanced    |
| Temporal split                     | Implemented |
| Initial feature experiments        | Completed   |
| Homophily analysis                 | Completed   |
| Initial supervised experiments     | Completed   |
| Random Forest / XGBoost comparison | In progress |
| Graph feature ablation             | Pending     |
| Explainability / SHAP              | Pending     |
| Forensic interpretation            | In progress |
| Final conclusions                  | Pending     |

## 7. Limitations

The current investigation has several limitations:

1. **Class imbalance:** Illicit wallets represent a small fraction of labeled observations.
2. **Incomplete labels:** A large proportion of wallets are classified as unknown.
3. **Temporal generalization:** The behavior and connectivity of wallets may change over time.
4. **Graph leakage:** Graph-derived features must be carefully constructed to avoid incorporating future or unavailable information.
5. **Retrospective homophily:** The current homophily experiment uses known labels and a graph without temporal edge filtering.
6. **Interpretability:** Predictive associations do not establish criminal intent or prove illicit activity.

These limitations are important when interpreting model performance and considering potential real-world applications.

## 8. Future Work

The next stages of the project are:

1. Complete and consolidate Random Forest and XGBoost experiments.
2. Compare models using identical temporal splits and evaluation metrics.
3. Perform controlled ablation experiments to quantify the contribution of graph features.
4. Investigate graph structural properties and their relationship with illicit behavior.
5. Evaluate model errors and explain individual predictions.
6. Explore graph representation learning and Graph Neural Networks if time and experimental results justify it.
7. Consolidate the findings into a forensic interpretation of illicit wallet behavior.

## 9. Project Objective

The central objective is not simply to maximize classification performance.

We aim to understand whether illicit Bitcoin wallets exhibit identifiable behavioral and structural patterns, determine whether graph information contributes meaningful predictive value, and investigate why machine learning models identify certain wallets as suspicious.

**The ultimate goal is to connect predictive performance with interpretable evidence about the structure and behavior of illicit activity in the Bitcoin network.**

---

_Project status: December 16, 2026._

_This README documents the current state of the investigation. Preliminary results are explicitly distinguished from experiments that remain in progress._
