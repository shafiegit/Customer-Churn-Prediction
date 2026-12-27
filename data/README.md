# Data provenance

Iranian Churn [Dataset]. (2020). UCI Machine Learning Repository. [DOI 10.24432/C5JW3Z](https://doi.org/10.24432/C5JW3Z) · [UCI record](https://archive.ics.uci.edu/dataset/563/iranian+churn+dataset) · [Original ZIP](https://archive.ics.uci.edu/static/public/563/iranian+churn+dataset.zip).

Released under the [Creative Commons Attribution 4.0 International license](https://creativecommons.org/licenses/by/4.0/). The included raw/churn.csv is the unchanged Customer Churn.csv file with a shorter filename. The charts, summaries and fitted model are derived here. UCI does not endorse this project.

SHA-256 of the raw CSV: `90d5fb6bd1630cd4de4b4d28fcf8b4cb92a8f6ab7484605b0799d47386f7dbe1`.

| Normalized field | Meaning and treatment |
|---|---|
| subscription_length | Tenure in months, which can exceed the observation period |
| charge_amount | Ordinal charge band. Seven rows contain 10 despite the documented 0–9 range. Retained as observed pending provider clarification. |
| seconds_of_use | Total call duration in seconds |
| frequency_of_use | Number of calls |
| frequency_of_sms | Number of texts |
| distinct_called_numbers | Count of distinct numbers called |
| call_failure | Failed call count |
| complains | Binary category, 0 no complaint, 1 complaint |
| tariff_plan | Category, 1 pay as you go, 2 contract |
| status, customer_value, age, age_group | Excluded from scoring |
| churn | Outcome at month 12, 1 left, 0 stayed |

Input aggregates cover the first nine months. Use the same observation window when scoring. The project normalizes column names in memory and preserves original source values.
