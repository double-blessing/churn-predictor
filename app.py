import json

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Customer Churn Predictor",
    page_icon="📉",
    layout="centered",
)


# ==========================
# Load model + preprocessing artifacts (cached so they load once)
# ==========================
@st.cache_resource
def load_artifacts():
    model = joblib.load("model.pkl")
    scaler = joblib.load("scaler.pkl")
    encoder = joblib.load("encoder.pkl")
    with open("metadata.json") as f:
        metadata = json.load(f)
    return model, scaler, encoder, metadata


model, scaler, encoder, metadata = load_artifacts()

num_cols = metadata["num_cols"]
cat_cols = metadata["cat_cols"]
final_columns = metadata["final_columns"]
decision_threshold = metadata.get("decision_threshold", 0.5)
numeric_ranges = metadata["numeric_ranges"]
categorical_options = metadata["categorical_options"]

# Friendly labels for the form (falls back to the raw column name)
LABELS = {
    "gender": "Gender",
    "SeniorCitizen": "Senior Citizen",
    "Partner": "Has a Partner",
    "Dependents": "Has Dependents",
    "tenure": "Tenure (months)",
    "PhoneService": "Phone Service",
    "MultipleLines": "Multiple Lines",
    "InternetService": "Internet Service",
    "OnlineSecurity": "Online Security",
    "OnlineBackup": "Online Backup",
    "DeviceProtection": "Device Protection",
    "TechSupport": "Tech Support",
    "StreamingTV": "Streaming TV",
    "StreamingMovies": "Streaming Movies",
    "Contract": "Contract Type",
    "PaperlessBilling": "Paperless Billing",
    "PaymentMethod": "Payment Method",
    "MonthlyCharges": "Monthly Charges ($)",
    "TotalCharges": "Total Charges ($)",
}


st.title("📉 Customer Churn Predictor")
st.write(
    "Fill in the customer's details below and the KNN model will predict "
    "whether they're likely to churn."
)

with st.form("churn_form"):
    st.subheader("Demographics")
    c1, c2, c3 = st.columns(3)
    with c1:
        gender = st.selectbox(LABELS["gender"], categorical_options["gender"])
    with c2:
        senior = st.selectbox(LABELS["SeniorCitizen"], ["No", "Yes"])
    with c3:
        partner = st.selectbox(LABELS["Partner"], categorical_options["Partner"])
    dependents = st.selectbox(LABELS["Dependents"], categorical_options["Dependents"])

    st.subheader("Account Info")
    c1, c2 = st.columns(2)
    with c1:
        tenure = st.slider(
            LABELS["tenure"],
            min_value=int(numeric_ranges["tenure"]["min"]),
            max_value=int(numeric_ranges["tenure"]["max"]),
            value=int(numeric_ranges["tenure"]["median"]),
        )
        contract = st.selectbox(LABELS["Contract"], categorical_options["Contract"])
        paperless = st.selectbox(LABELS["PaperlessBilling"], categorical_options["PaperlessBilling"])
    with c2:
        monthly_charges = st.number_input(
            LABELS["MonthlyCharges"],
            min_value=0.0,
            max_value=float(numeric_ranges["MonthlyCharges"]["max"] * 1.5),
            value=float(numeric_ranges["MonthlyCharges"]["median"]),
            step=0.5,
        )
        total_charges = st.number_input(
            LABELS["TotalCharges"],
            min_value=0.0,
            max_value=float(numeric_ranges["TotalCharges"]["max"] * 1.5),
            value=float(numeric_ranges["TotalCharges"]["median"]),
            step=10.0,
        )
        payment_method = st.selectbox(LABELS["PaymentMethod"], categorical_options["PaymentMethod"])

    st.subheader("Services")
    c1, c2, c3 = st.columns(3)
    with c1:
        phone_service = st.selectbox(LABELS["PhoneService"], categorical_options["PhoneService"])
        multiple_lines = st.selectbox(LABELS["MultipleLines"], categorical_options["MultipleLines"])
        internet_service = st.selectbox(LABELS["InternetService"], categorical_options["InternetService"])
    with c2:
        online_security = st.selectbox(LABELS["OnlineSecurity"], categorical_options["OnlineSecurity"])
        online_backup = st.selectbox(LABELS["OnlineBackup"], categorical_options["OnlineBackup"])
        device_protection = st.selectbox(LABELS["DeviceProtection"], categorical_options["DeviceProtection"])
    with c3:
        tech_support = st.selectbox(LABELS["TechSupport"], categorical_options["TechSupport"])
        streaming_tv = st.selectbox(LABELS["StreamingTV"], categorical_options["StreamingTV"])
        streaming_movies = st.selectbox(LABELS["StreamingMovies"], categorical_options["StreamingMovies"])

    submitted = st.form_submit_button("Predict Churn", use_container_width=True)


if submitted:
    # Build a single-row DataFrame matching the raw training schema
    raw_input = {
        "gender": gender,
        "SeniorCitizen": 1 if senior == "Yes" else 0,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone_service,
        "MultipleLines": multiple_lines,
        "InternetService": internet_service,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless,
        "PaymentMethod": payment_method,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges,
    }
    input_df = pd.DataFrame([raw_input])

    # Same preprocessing pipeline as training: split num/cat -> OHE -> concat -> scale
    input_num = input_df[num_cols]
    input_cat = input_df[cat_cols]

    input_cat_encoded = pd.DataFrame(
        encoder.transform(input_cat),
        columns=encoder.get_feature_names_out(),
        index=input_df.index,
    )

    input_processed = pd.concat([input_num, input_cat_encoded], axis=1)
    input_processed = input_processed[final_columns]  # enforce training column order

    input_scaled = scaler.transform(input_processed)

    probability = model.predict_proba(input_scaled)[0][1]
    prediction = 1 if probability >= decision_threshold else 0

    st.divider()
    if prediction == 1:
        st.error(f"⚠️ **Likely to Churn** — probability: {probability:.1%}")
    else:
        st.success(f"✅ **Likely to Stay** — churn probability: {probability:.1%}")

    st.progress(min(max(probability, 0.0), 1.0))
    st.caption(
        f"This prediction comes from a KNN classifier (k=25) with a tuned "
        f"decision threshold ({decision_threshold:.2f} instead of the default "
        f"0.5) to catch more actual churners. On the held-out test set: "
        f"~75% accuracy, ~81% recall on churners, ~52% precision on churners."
    )

st.divider()
with st.expander("About this model"):
    st.write(
        "- **Algorithm:** K-Nearest Neighbors (k=11), chosen via cross-validation\n"
        "- **Preprocessing:** One-hot encoding for categorical features, "
        "standard scaling for numeric features\n"
        "- **Dataset:** IBM Telco Customer Churn (7,043 customers, 21 features)\n"
        "- **Known limitation:** Precision/recall on the churn class is lower "
        "than the no-churn class due to class imbalance in the dataset"
    )
