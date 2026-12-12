# Mental Health in Technology-related Jobs - Unsupervised Learning Case Study

Code for the case study of *DLBDSMLUSL01 - Machine Learning: Unsupervised Learning
and Feature Engineering* (IU International University of Applied Sciences), Task 1.

The pipeline clusters respondents of the OSMI Mental Health in Tech Survey 2016
and produces all figures and tables referenced in the written case study.

## Reproduction

1. Download the OSMI 2016 CSV from
   <https://www.kaggle.com/osmi/mental-health-in-tech-2016> and place it in `data/`.
2. Install dependencies and run the pipeline:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python analysis.py
```

All 20 figures are written to `figures/` and all tables to `outputs/`.
The run is deterministic (fixed random seed 42).

## Pipeline stages

1. **Exploratory data analysis** - missing-value profile, age distribution.
2. **Preprocessing** - age outlier removal (18–75), rule-based gender
   standardization (three groups; unrecognized entries become missing),
   removal of features with >50% missingness, high-cardinality free text and
   the US-only state questions. Inferred skips under the questionnaire's
   branching rules keep an explicit "Not applicable" category (a column is
   treated as gated when >=90% of an ineligible subgroup left it blank - an
   inference from the response pattern, as the formal routing specification
   is not distributed with the data); unexplained residual
   non-response keeps its own "No answer" category when substantial (>5% of
   a column) and is mode-imputed when sporadic; numeric gaps are
   median-imputed (decisions logged in `outputs/imputation_decisions.csv`).
   The multi-select work-position field (264 distinct "|"-joined combinations)
   is decomposed into one indicator per role (12 roles) for profiling.
3. **Feature engineering** - one-hot encoding for all categorical features
   (no label encoding; rare countries grouped into "Other"), standardization.
4. **Feature association analysis** - bias-corrected Cramér's V for categorical
   pairs, Spearman rank correlation for ordinal items and age.
5. **Dimensionality reduction** - PCA retaining ~90% of variance, t-SNE for
   2D visualization.
6. **Clustering** - K-Means with elbow/silhouette model selection, compared
   against Ward hierarchical clustering (adjusted Rand index) and a DBSCAN
   settings grid, plus two sensitivity checks (explicit routing indicators
   removed; one-hot columns unscaled) and a second-stage clustering within
   the core workforce, which holds the two employment screening gates
   constant.
7. **Cluster profiling** - sizes, profile heatmap, key feature distributions.
8. **Workplace-climate segmentation** - all employed respondents clustered on
   the eleven questions about their current employer's handling of mental
   health only (plain one-hot, so every question has equal weight; K-Means).
   The number of segments is the largest k at which every segment stays
   highly stable under bootstrap resampling (mean Jaccard >= 0.85, Hennig
   2007). Segments are then compared on characteristics that were not inputs
   (perceived stigma, role, company size, remote work and, in aggregate only,
   health status).
9. **Outputs** - `analysis_summary.json` plus CSV tables in `outputs/`.

## Key outputs

| File | Content |
|---|---|
| `outputs/processed_data.csv` | Feature-engineered matrix used for clustering |
| `outputs/clustered_respondents.csv` | Cleaned dataset with cluster assignments |
| `outputs/column_descriptions.csv` | Code-to-question mapping |
| `outputs/analysis_summary.json` | Pipeline configuration and key metrics |
| `outputs/feature_association_*.csv` | Cramér's V / Spearman association tables |
| `outputs/climate_model_selection.csv` | Silhouette, bootstrap Jaccard and Ward agreement per k |
| `outputs/climate_segment_profiles.csv` | Answer shares per climate segment |
| `outputs/climate_segment_context.csv` | Non-input characteristics per climate segment |
