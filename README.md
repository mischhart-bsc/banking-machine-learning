# Banking Machine Learning: Credit Card Affinity Model


The marketing department of the "Czech Fin Banka" plans a campaign for a new credit card with a limited budget. This project builds a **product affinity model** that ranks the customers without a credit card by their likelihood to buy one. It delivers a prioritised campaign list, an understandable profile of the target group and a design for a controlled campaign test.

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
| `trans.csv` | Transactions (~1.06 million, 1993–1998) with amount and balance |
| `loan.csv` | Loans (682) with grant date, amount, duration and payments |
| `order.csv` | Permanent orders (no date, therefore not used) |
| `district.csv` | Demographic and economic statistics per district (77) |

The full schema is described in `data/AML_MC_Data_Description_PKDD99_DiscoveryChallenge-1757941685.pdf`.

## Repository structure

```
banking-machine-learning/
├── main.ipynb          # complete analysis (data understanding → modelling → recommendations)
├── environment.yml     # conda environment with all required libraries
├── data/               # data description (PDF); put the raw CSV files here (not tracked)
└── README.md
```

Not tracked (see `.gitignore`): the raw CSV files, `catboost_info/` (CatBoost training logs)  and Jupyter checkpoints.

## Setup and execution

Requires [Miniforge](https://github.com/conda-forge/miniforge) or another conda installation.

```bash
conda env create -f environment.yml
conda activate aml_projekt
jupyter lab
```

Open `main.ipynb` and run **Restart Kernel & Run All Cells**. The notebook reads the data from `data/` relative to its own location, so start Jupyter from the repository folder. A full run takes about 5–10 minutes, most of it in the hyperparameter search of the candidate models (section 6). All random steps use fixed seeds, so the results are reproducible.

## Structure of the notebook

| Section | Content | Deliverable |
|---|---|---|
| 1 | Setup & imports | |
| 2.1 | Entity-relationship diagram (columns and cardinalities computed from the data) | 1 |
| 2.2 | Data exploration & data quality | 2 |
| 3 | Study design: cohort and fair reference date | |
| 3.1 | Buyers and non-buyers with complete 12-month rollup | 4 |
| 3.2 | Purchase dates vs. reference dates, account-age check | 5 |
| 4.1–4.2 | Feature engineering (12-month rollup, client, loan and district features) | |
| 4.3 | Data pipeline overview (flow chart with excluded records) | 3 |
| 4.4 | Overview of the 30 predictive features | 6 |
| 4.5 | Monthly wealth and turnover of accounts 14 and 18 | 7 |
| 4.6 | Data split strategy | 8 |
| 5 | Baseline model | 9 |
| 6 | Candidate models, parametrisation, ablation study | 10 |
| 7 | Model comparison via cross-validation and on the test set, model selection | 11 |
| 8 | Feature importance of all models (permutation importance, SHAP) | 12 |
| 9.1–9.2, 9.5 | Top-5 % / top-10 % lists and their consistency across models | 13 |
| 9.3–9.4, 9.6 | Lift curve, break-even analysis, campaign list, target group profile for marketing | 14 |
| 10 | Summary, recommendations, campaign test design (2×2 test & control) | |
| 11 | AI-tool reflection | |

## Approach

1. **Study design (cohort definition)**
   - Only account **owners** are considered (no disponents, so no household receives several letters). **Junior cards** and **customers under 18** are excluded.
   - **Buyers:** the card issue date is the reference date (`ref_date`).
   - **Non-buyers:** each one gets a *fair comparison date*, drawn at random from the buyers' issue dates and restricted to dates where the account has at least 12 months of history and is still active. Both groups therefore cover the same periods, and the model learns behaviour instead of time effects.
2. **Feature engineering (12-month rollup):** all features are computed from the 12 months **before** `ref_date` only (balance statistics, money flows, transaction types, loans granted before `ref_date`, age, gender, district statistics). Information from after `ref_date` (loan status, permanent orders) is excluded to avoid leakage.
3. **Modelling:** stratified train/test split (75/25) and 5-fold stratified cross-validation shared by all models.
   - **Baseline (as specified):** logistic regression with age, gender, domicile region, wealth and turnover in the month before `ref_date`.
   - **Candidates:** logistic regression, XGBoost, LightGBM and CatBoost on the 30 features of the 12-month rollup, tuned with `RandomizedSearchCV`.
4. **Evaluation & interpretation:** cross-validation boxplots, ROC and precision-recall curves, ablation study, permutation importance for all models, SHAP for the final model, overlap of the top-N lists, lift, cumulative gains and break-even analysis.
5. **Recommendation:** campaign list of the top-scored customers without a card, target-group profile and a 2×2 test & control design with holdout groups.

## Results

The final model is **CatBoost**, chosen on the cross-validation results only.

| Model | Features | CV AUC | CV AP | Test AUC | Test AP | Lift top 10 % (test) |
|---|---|---|---|---|---|---|
| Baseline (logistic regression) | 5 inputs, month before `ref_date` | 0.849 | 0.386 | 0.853 | 0.371 | 2.6 |
| Logistic regression | 30 features, 12 months | 0.874 | 0.447 | 0.850 | 0.391 | 2.8 |
| XGBoost | 30 features, 12 months | 0.877 | 0.472 | 0.881 | 0.479 | 3.5 |
| LightGBM | 30 features, 12 months | 0.877 | 0.470 | 0.885 | 0.507 | 4.0 |
| **CatBoost (final model)** | 30 features, 12 months | **0.879** | **0.480** | **0.889** | **0.500** | **3.5** |

*AP = average precision (random = 0.14, the share of buyers).*

**Main insights**
- **Feature engineering adds the most value** (logistic regression: CV AUC 0.849 → 0.874 with the 12-month features). The tree models add a smaller gain that shows mainly at the top of the ranking. The three boosting models are practically equivalent.
- **The account balance is the dominant driver** in every model (about 78 % of the SHAP importance of CatBoost). Its effect levels off above about 45,000 CZK.
- **Not a single buyer had an average balance below about 30,000 CZK** in the year before the purchase. This suggests a minimum-balance rule for issuing cards, which should be confirmed with product management.
- **Baseline and model select different customers:** their top-5 % lists share only 10 % of the customers. Customers chosen only by CatBoost are buyers in 57 % of the cases, those chosen only by the baseline in 30 %.
- **Target group (top 10 %):** almost twice the balance (+89 %) and 79 % more incoming money than the other customers without a card, working age (Ø 45 years) and far fewer pensioners (7 % vs. 22 %).
- **Break-even:** with assumed costs of 5 CZK per letter and 50 CZK profit per card, contacting up to the top 40 % pays off. The more expensive the letters, the shorter the optimal list and the larger the advantage of the model over the baseline.

**Recommendations**
1. Start with the **top 10 %** of the customers without a card (355 customers) and extend to the top 20–40 % if the campaign test confirms the buyer rates and the cost per letter is low.
2. Clarify the **minimum-balance rule** with product management.
3. Run the campaign as a **controlled test** (50/50 holdout among the top scorers, random control group from eligible customers) to measure both model impact and campaign uplift.

Exact numbers can vary slightly between library versions; the notebook is the reference.

## Limitations

- Non-buyers are customers who did not buy a card **until the end of the data (1998)**; real campaign performance will be lower than the offline test results.
- The model measures **propensity** (who is likely to buy), not **uplift** (whose decision is changed by a letter); the proposed campaign test is designed to measure the latter.
- Part of the model's accuracy probably comes from reproducing the bank's issuing rule (minimum balance).
- The test set contains only 146 buyers; results for small lists fluctuate.

## Use of AI tools

AI tools (Claude) were used during development for explanations, debugging, reviews against the requirements and parts of the code and text. Their use is documented and reflected in section 11 of the notebook.
