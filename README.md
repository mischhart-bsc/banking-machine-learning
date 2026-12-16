# Banking Machine Learning: Credit Card Affinity Model

Mini-Challenge for the module *Applied Machine Learning* (AML) at FHNW.

The marketing department of the "Czech Fin Banka" plans a campaign for a new credit card with a limited budget. This project builds a **product affinity model** that ranks customers without a credit card by their likelihood to buy one, so that only the most promising customers are contacted.

**Author:** Mischa Hartmann

## Data

PKDD'99 Discovery Challenge – Financial Dataset (Berka, 1999), anonymized data of a Czech bank (1993–1998).

The CSV files are **not part of this repository** (see `.gitignore`). To run the notebook, place them in `data/` as semicolon-separated files. They are provided via the FHNW AML course space and are also publicly available as the PKDD'99 / Berka financial dataset.

| File | Content |
|---|---|
| `account.csv` | Accounts (4,500) with district and opening date |
| `client.csv` | Clients (5,369) with birth number (encodes birth date and gender) and district |
| `disp.csv` | Links clients to accounts (owner / disponent) |
| `card.csv` | Credit cards (892) with type and issue date: **the target event** |
| `trans.csv` | Transactions (~1.06 million) with amount and balance |
| `loan.csv` | Loans with grant date, amount, duration and payments |
| `order.csv` | Permanent orders (no date, therefore not used directly) |
| `district.csv` | Demographic and economic statistics per district |

The full schema is described in `data/AML_MC_Data_Description_PKDD99_DiscoveryChallenge-1757941685.pdf`.

## Repository structure

```
banking-machine-learning/
├── main.ipynb          # complete analysis (data understanding → modelling → recommendations)
├── environment.yml     # conda environment with all required libraries
├── data/               # data description (PDF); put the raw CSV files here (not tracked)
└── README.md
```

## Setup

Requires [Miniforge](https://github.com/conda-forge/miniforge) or another conda installation.

```bash
conda env create -f environment.yml
conda activate aml_projekt
jupyter lab
```

Open `main.ipynb` and run **Restart Kernel & Run All Cells**. The notebook reads the data from `data/` relative to its own location, so start Jupyter from the repository folder. A full run takes a few minutes, most of it in the hyperparameter search of the candidate models.

## Approach

1. **Study design (cohort definition)**
   - Only account **owners** are considered (no disponents, to avoid several letters per household); **junior cards** and **customers under 18** are excluded, as required by product management.
   - **Buyers:** the card issue date is the reference date (`ref_date`).
   - **Non-buyers:** each one gets a *fair comparison date*, drawn at random from the buyers' issue dates and restricted to dates where the account has at least 12 months of history and is still active. This gives both groups the same time distribution, so the model learns behaviour instead of time effects.
2. **Feature engineering (12-month rollup):** all features are computed from the 12 months **before** `ref_date` only (balance statistics, money flows, transaction types, loans granted before `ref_date`, age, gender, district statistics). Information from after `ref_date` (e.g. loan status, permanent orders) is excluded to avoid leakage.
3. **Modelling:** stratified train/test split (75/25) and 5-fold stratified cross-validation shared by all models.
   - **Baseline (as specified):** logistic regression with age, gender, domicile region, wealth and turnover in the month before `ref_date`.
   - **Candidates:** logistic regression, XGBoost, LightGBM and CatBoost on the 12-month features, tuned with `RandomizedSearchCV`.
4. **Evaluation & interpretation:** ROC and precision-recall curves, ablation study, SHAP explanations, lift and cumulative gains, top-N comparison.
5. **Recommendation:** campaign list of the top-scored customers without a card and a 2×2 test & control design with holdout groups to measure model impact and campaign uplift.

## Results (summary)

| Model | Features | CV AUC | Test AUC |
|---|---|---|---|
| Baseline (logistic regression) | 5 inputs, month before `ref_date` | 0.849 | 0.853 |
| Logistic regression | 12-month features | 0.874 | 0.850 |
| XGBoost | 12-month features | 0.877 | 0.885 |
| LightGBM | 12-month features | 0.877 | 0.885 |
| **CatBoost (final model)** | 12-month features | **0.879** | **0.889** |

- The tree-based models clearly outperform the baseline among the top-ranked customers (average precision ≈ 0.50 vs. ≈ 0.37); targeting the top 10 % reaches about 3.5× more buyers than a random selection.
- The **account balance** is by far the most important driver, with a threshold effect between roughly 35,000 and 45,000; young customers show a markedly lower affinity.
- Exact numbers can vary slightly between runs and library versions; the notebook is the reference.

## Notes

- Non-buyers are customers who did not buy a card until the end of the data (1998). Real campaign performance is expected to be lower than the offline test results.
- The model measures **propensity** (who is likely to buy), not **uplift** (whose decision is changed by a letter); the proposed campaign test is designed to measure the latter.
- AI tools were used during development; their use is documented in the notebook (section 11).
