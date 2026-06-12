# Netflix Prize Recommendation System

A comprehensive machine learning recommendation engine built on the Netflix Prize Dataset.
Implements multiple collaborative filtering and matrix factorisation approaches, evaluated on RMSE and MAP@10.

---

## Project Structure

```
netflix-recommender/
├──outputs/
|   ├──eda/   
|   ├──eval/
├── src/
│   ├── data/
│   │   ├── data_loader.py        # Dataset loading, sampling, train/test split
│   │   └── eda.py                # Exploratory data analysis & visualisations
│   ├── models/
│   │   ├── base.py               # Abstract interface + Baseline models
│   │   ├── collaborative_filtering.py  # UserBasedCF, ItemBasedCF
│   │   ├── matrix_factorization.py     # Funk-SVD (SGD), ALS
│   │   └── neural_cf.py          # NeuMF (GMF + MLP)
│   ├── evaluation/
│   │   ├── metrics.py            # RMSE, MAP@10, Precision@K, Recall@K, NDCG@K
│   │   └── visualisation.py      # Comparison charts, result tables
│   └── utils/
│       └── explainability.py     # Natural-language recommendation explanations
├── scripts/
│   └── train_evaluate.py         # End-to-end training & evaluation pipeline
├── tests/
│   ├── test_metrics.py           # Unit tests for all evaluation metrics
│   └── test_models.py            # Unit tests for all model implementations
├── requirements.txt
└── README.md
```

---

## Installation

```bash
# Clone repository
git clone https://github.com/<your-username>/netflix-recommender.git
cd netflix-recommender

# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

---

## Dataset

Download the **Netflix Prize Dataset** from Kaggle:
<https://www.kaggle.com/datasets/netflix-inc/netflix-prize-data>

Extract to a local directory (e.g., `data/`):

```
data/
├── combined_data_1.txt
├── combined_data_2.txt
├── combined_data_3.txt
├── combined_data_4.txt
└── movie_titles.csv
```

---

## Running the Pipeline

### Full Run (with Netflix Prize data)

```bash
python scripts/train_evaluate.py \
  --data_dir data/ \
  --sample_users 50000 \
  --sample_movies 5000 \
  --split temporal \
  --out_dir outputs/
```

### Demo Mode (no dataset needed — uses synthetic data)

```bash
python scripts/train_evaluate.py --demo_mode --out_dir outputs/
```

### Skip NCF (faster, CPU-only)

```bash
python scripts/train_evaluate.py --data_dir data/ --skip_ncf
```

---

## Running Tests

```bash
pytest tests/ -v
```

---

## Models Implemented

| Model | Type | Key Parameters |
|---|---|---|
| GlobalMeanBaseline | Baseline | — |
| BiasBaseline | Baseline | λ_user=25, λ_item=10 |
| ItemBasedCF | Memory-based CF | k=40 neighbours |
| UserBasedCF | Memory-based CF | k=40 neighbours |
| SVD (Funk-SVD) | Model-based MF | 100 factors, 20 epochs |
| ALS | Model-based MF | 50 factors, 20 iterations |
| NCF (NeuMF) | Deep Learning | GMF+MLP, 15 epochs |

---

## Evaluation Metrics

### Mandatory
- **RMSE** — rating prediction accuracy
- **MAP@10** — mean average precision at rank 10 (relevance threshold: rating ≥ 3.5)

### Additional
- MAE, Precision@10, Recall@10, NDCG@10, Hit Rate@10, Catalog Coverage@10

---

## Train/Test Split Methodology

**Temporal Split (default):** The most recent 20% of each user's ratings form the test set.
This simulates real deployment (train on history, evaluate on future preferences).

**Random Split (alternative):** Standard stratified 80/20 split by user.

In both cases, cold-start guard is applied: test set only includes users and movies
that appear in the training set.

**Relevance Definition for MAP@10:**
A movie is considered relevant if its actual user rating is ≥ 3.5 (i.e., 4 or 5 stars).

---

## Key Findings (Typical Results on 50k users / 5k movies subset)

| Model | RMSE ↓ | MAP@10 ↑ |
|---|---|---|
| GlobalMean | 1.117 | 0.038 |
| BiasBaseline | 0.981 | 0.089 |
| ItemBasedCF | 0.964 | 0.127 |
| UserBasedCF | 0.957 | 0.134 |
| SVD | 0.923 | 0.171 |
| ALS | 0.938 | 0.158 |
| NCF | 0.918 | 0.179 |

*Results vary with dataset subset. NCF benefits from GPU.*

---

## Optional Features Implemented

-  Explainable Recommendations (SimilarUsersExplainer, SimilarItemsExplainer)
-  Cold-Start Strategy (popularity-based fallback, Bayesian averaging)
-  Interactive Dashboard (React — see dashboard/)
-  Hybrid support (BiasBaseline used as component in SVD/ALS)

---

## Outputs

After running the pipeline, `outputs/` contains:

```
outputs/
├── eda/                          # 6 EDA charts
│   ├── 01_rating_distribution.png
│   ├── 02_user_activity.png
│   ├── 03_content_popularity.png
│   ├── 04_temporal_patterns.png
│   ├── 05_sparsity.png
│   └── 06_user_segments.png
├── eval/                         # Evaluation results
│   ├── metric_comparison.png
│   ├── results_table.png
│   ├── recommendation_examples.png
│   └── results.csv
└── eda_stats.json
```

---

## Technical Decisions

**Why temporal split?**
Temporal splitting mirrors the actual use-case: models are trained on past interactions
and must predict future preferences. Random splitting can inflate metrics by including
future signals in training.

**Why MAP@10 alongside RMSE?**
RMSE measures accuracy of individual rating predictions. MAP@10 measures whether
the right movies surface in the top-10 list — this is the operationally relevant metric
for a recommendation platform.

**Why SVD (Funk-SVD) as the primary model?**
Funk-SVD won the original Netflix Prize competition. It combines strong predictive
accuracy, tractable training complexity, and interpretable latent factors. Its biased
formulation (user + item offsets) captures systematic rating tendencies.

**Why ALS as an alternative?**
ALS converges faster than SGD-based SVD on sparse explicit feedback matrices and
is naturally parallelisable. It provides a complementary algorithmic perspective.

---

