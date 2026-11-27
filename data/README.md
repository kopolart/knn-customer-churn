# Dataset — `Customer_Transactions.csv`

A **synthetic** customer-transaction dataset built for teaching binary
classification: 10,000 customers, 14 columns, and a churn rate of **10.9 %**
(1,090 churned / 8,910 retained). The imbalance is intentional -- it is what
makes accuracy alone a misleading metric.

## Schema

| # | Column | Type | Description |
|---|--------|------|-------------|
| 1 | `customer_id` | int | Unique customer key (dropped before modelling). |
| 2 | `age` | int | Age in years, 18-70. |
| 3 | `gender` | string | `Male` / `Female`. |
| 4 | `country` | string | One of 10 countries. |
| 5 | `annual_income` | int | Annual income in USD. |
| 6 | `spending_score` | int | Behavioural score, 1-100. |
| 7 | `num_purchases` | int | Orders placed. |
| 8 | `avg_purchase_value` | float | Mean order value in USD. |
| 9 | `membership_years` | int | Years since sign-up. |
| 10 | `website_visits_per_month` | int | Monthly site visits. |
| 11 | `cart_abandon_rate` | float | Share of abandoned carts, 0-1. |
| 12 | `churned` | int | **Target**: `1` = churned, `0` = retained. |
| 13 | `feedback_text` | string | Short free-text comment (dropped). |
| 14 | `last_purchase_date` | date | Date of the last order (dropped). |

## Why three columns are dropped

- `customer_id` -- an arbitrary identifier with no predictive meaning.
- `feedback_text` -- free text; the notebook does not perform NLP on it.
- `last_purchase_date` -- a raw date; the distance-based model needs numbers,
  and using it as-is would leak recency straight into the label.

## Provenance and licence

The file is generated data, distributed with the exercise so that every number
in the README can be reproduced offline. It contains no real customers. The
code in this repository is MIT licensed; the CSV is provided for educational
use -- swap in `--data path/to/your.csv` to run the pipeline on your own
export with the same column names.