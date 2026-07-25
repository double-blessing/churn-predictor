# Customer Churn Predictor (Streamlit)

A Streamlit web app around your KNN churn-prediction model, trained on the
IBM Telco Customer Churn dataset.

## Folder contents

```
churn_app/
├── app.py              # Streamlit web app
├── train_model.py      # Training script (produces the .pkl files + metadata.json)
├── model.pkl            # Trained KNeighborsClassifier (k=11)
├── scaler.pkl            # Fitted StandardScaler
├── encoder.pkl            # Fitted OneHotEncoder
├── metadata.json           # Column info used to build the form + preprocessing
├── data/Telco-Customer-Churn.csv   # Training dataset
└── requirements.txt
```

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py
```

This opens the app in your browser (usually http://localhost:8501). Fill in
the customer's details and click **Predict Churn** to get a Yes/No
prediction plus churn probability.

## Retraining

If you want to change the model (different k, different data, etc.), edit
`train_model.py` and rerun:

```bash
python train_model.py
```

This regenerates `model.pkl`, `scaler.pkl`, `encoder.pkl`, and
`metadata.json` — the Streamlit app reads all four at startup, so it will
automatically pick up the new model on next run (no code changes needed as
long as the feature set/columns stay the same).

## Notes on the model

- **Algorithm:** KNN with k=11, the best value found via 5-fold
  stratified cross-validation in your `KNN__Model_Building_.ipynb` notebook.
- **Test accuracy:** ~79%, but recall on churners (the minority class,
  ~26% of customers) is meaningfully lower than on non-churners — this is
  flagged in the app itself as a known limitation.
- **Preprocessing pipeline** (must stay identical between training and
  inference, which is why the app reuses the exact same `encoder.pkl` /
  `scaler.pkl` / column order): split numeric vs categorical → one-hot
  encode categoricals (drop first) → concatenate → standard-scale
  everything.
