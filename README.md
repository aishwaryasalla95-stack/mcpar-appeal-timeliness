# Appeal Timeliness Across Medicaid Managed Care Plans

**Which plan characteristics are associated with late appeal decisions?**
An analysis of 177,973 responses from the 2024 CMS Managed Care Program Annual Report (MCPAR), covering 694 plans, 124 programs, and 46 states and territories.

This is the Medicaid managed care section (Research Question 3) of a three-person Health Informatics capstone at the University of North Texas, Fall 2026.

**Author:** Aishwarya Salla | [LinkedIn](https://www.linkedin.com/in/aishwarya-salla-06626325b/)

## Key findings

- **Most plans are on time.** The median plan resolved 99.2% of appeals on time. Across all 577,562 appeals in the 433-plan sample, 91.2% were on time.
- **Delays are concentrated.** 45 plans resolved fewer than 80% of appeals on time, and 21 of them were in Pennsylvania.
- **Higher appeal volume goes with more late appeals.** Each standard-deviation increase in appeal volume was associated with 1.73 times the odds of late resolution (95% CI 1.13-2.65).
- **Prior authorization data was nearly absent.** Only 2 of 694 plans reported decision times, so appeal timeliness was used as a proxy.

![Odds ratios from three regression models](figures/chart6_regression_forest_plot.png)

![States with the most late appeals](figures/chart4_states_late_appeals.png)

## Methods

1. **Cleaning:** removed hidden characters from 3,474 plan-name cells, standardized missing values, reshaped the data to one row per plan, and flagged impossible values.
2. **Group comparisons:** Kruskal-Wallis tests with Holm-adjusted Mann-Whitney follow-ups.
3. **Modeling:** fractional logistic regression with state-clustered standard errors.
4. **Robustness:** ordinary least squares comparison and leave-out-state checks.

## Repository contents

| Path | Description |
|---|---|
| `MCPAR_Q3_Analysis.ipynb` | Full analysis with charts and interpretation |
| `scripts/clean_mcpar.py` | Builds the cleaned plan-level and program-level tables |
| `scripts/run_analysis.py` | Runs the tests, models, and sensitivity checks |
| `data/processed/` | Cleaned data |
| `data/data_dictionary.csv` | Column definitions |
| `results/` | Statistical results |
| `figures/` | Charts |

## Run it yourself

1. Install the packages: `pip install -r requirements.txt`
2. Download the [2024 MCPAR file](https://download.medicaid.gov/data/mmcc-mcpar-puf-2024.csv) and save it as `data/raw/mmcc-mcpar-puf-2024.csv`.
3. From the main folder, run `python scripts/clean_mcpar.py` and then `python scripts/run_analysis.py`, or open the notebook.

## Limitations

- Appeal timeliness is related to prior authorization speed but is not the same thing.
- Data is self-reported, and states define "timely" differently.
- Payer-family and benefit-category labels were inferred from names.
- With both Pennsylvania and Kentucky removed, the main volume estimate was similar (1.69) but no longer statistically significant (95% CI 0.93-3.07).
- Results are associations, not evidence of cause.

## Data source

Centers for Medicare & Medicaid Services, [MCPAR public use file](https://data.medicaid.gov/dataset/66da70e7-228e-41aa-b041-6f9e433ff237). The data is public and contains no patient-level information.
