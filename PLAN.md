# Customer Churn Prediction • implementation plan

1. Verify a public dataset, reuse terms, target definition and observation window. Save the original file with provenance and a checksum.
2. Audit types, missing values, labels, duplicates and potential leakage. Define the prediction moment and excluded fields.
3. Reserve a stratified test set. Use training rows for exploratory charts and pipeline design.
4. Fit imputers, categorical encoders and numeric scalers inside each cross-validation fold. Compare logistic regression, a decision tree, random forest and gradient boosting against a baseline.
5. Select by mean validation average precision to prioritize churners under imbalance. Inspect train-validation gaps. Evaluate the winner on held-out data, plot diagnostics and persist the fitted pipeline.
6. Build a Streamlit form using the same feature contract. Test input handling, saved-model predictions and the app.
7. Document the actual results, limitations, setup and rerun commands. Verify a full run before delivery.
