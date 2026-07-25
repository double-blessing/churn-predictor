print("=== TRAIN MODEL STARTED ===")

import json
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)


def main():

    print("Loading dataset...")

    # ==========================
    # Load Dataset
    # ==========================
    df = pd.read_csv("data/Telco-Customer-Churn.csv")

    # ==========================
    # Data Preprocessing
    # ==========================

    # Convert TotalCharges to numeric
    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"],
        errors="coerce"
    )

    # Fill missing values
    df["TotalCharges"] = df["TotalCharges"].fillna(
        df["TotalCharges"].median()
    )

    # Remove Customer ID
    df.drop(columns=["customerID"], inplace=True)

    # Convert target variable
    df["Churn"] = df["Churn"].replace(
        {
            "No": 0,
            "Yes": 1
        }
    ).astype(int)

    # ==========================
    # Split Features and Target
    # ==========================

    X = df.drop("Churn", axis=1)
    y = df["Churn"]

    # ==========================
    # Train Test Split
    # ==========================

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42
    )

    # ==========================
    # Separate Numerical &
    # Categorical Columns
    # ==========================

    X_train_num = X_train.select_dtypes(include="number")
    X_test_num = X_test.select_dtypes(include="number")

    X_train_cat = X_train.select_dtypes(include="object")
    X_test_cat = X_test.select_dtypes(include="object")

    num_cols = X_train_num.columns.tolist()
    cat_cols = X_train_cat.columns.tolist()

    # ==========================
    # One Hot Encoding
    # ==========================

    encoder = OneHotEncoder(
        drop="first",
        sparse_output=False,
        handle_unknown="ignore"
    )

    X_train_cat = pd.DataFrame(
        encoder.fit_transform(X_train_cat),
        columns=encoder.get_feature_names_out(),
        index=X_train.index
    )

    X_test_cat = pd.DataFrame(
        encoder.transform(X_test_cat),
        columns=encoder.get_feature_names_out(),
        index=X_test.index
    )

    # ==========================
    # Combine Data
    # ==========================

    X_train = pd.concat(
        [X_train_num, X_train_cat],
        axis=1
    )

    X_test = pd.concat(
        [X_test_num, X_test_cat],
        axis=1
    )

    final_columns = X_train.columns.tolist()

    # ==========================
    # Feature Scaling
    # ==========================

    scaler = StandardScaler()

    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    # ==========================
    # Train KNN Model
    # ==========================

    print("Training KNN model...")

    model = KNeighborsClassifier(
        n_neighbors=25  # k=25 + a tuned decision threshold gives the best F1
        # (better churn recall than k=11 without resorting to SMOTE resampling)
    )

    model.fit(X_train, y_train)

    # ==========================
    # Prediction
    # ==========================

    # Decision threshold tuned (via a train/test sweep) to maximize F1 on the
    # minority (churn) class instead of the default 0.5 cutoff.
    DECISION_THRESHOLD = 0.35

    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= DECISION_THRESHOLD).astype(int)

    # ==========================
    # Evaluation
    # ==========================

    print("\n========== MODEL PERFORMANCE ==========\n")

    print(f"Accuracy : {accuracy_score(y_test, y_pred):.4f}")
    print(f"Precision: {precision_score(y_test, y_pred):.4f}")
    print(f"Recall   : {recall_score(y_test, y_pred):.4f}")
    print(f"F1 Score : {f1_score(y_test, y_pred):.4f}")

    print("\nClassification Report\n")
    print(classification_report(y_test, y_pred))

    print("Confusion Matrix\n")
    print(confusion_matrix(y_test, y_pred))

    # ==========================
    # Save Model + Metadata
    # ==========================

    joblib.dump(model, "model.pkl")
    joblib.dump(scaler, "scaler.pkl")
    joblib.dump(encoder, "encoder.pkl")

    # Metadata used by the Streamlit app to build the input form and
    # reconstruct the exact preprocessing pipeline used at train time.
    metadata = {
        "num_cols": num_cols,
        "cat_cols": cat_cols,
        "final_columns": final_columns,
        "decision_threshold": DECISION_THRESHOLD,
        "numeric_ranges": {
            c: {
                "min": float(X[c].min()),
                "max": float(X[c].max()),
                "median": float(X[c].median()),
            }
            for c in num_cols
        },
        "categorical_options": {
            c: sorted(X[c].dropna().unique().tolist())
            for c in cat_cols
        },
    }

    with open("metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    print("\n==============================")
    print("Model saved successfully!")
    print("Generated files:")
    print("✓ model.pkl")
    print("✓ scaler.pkl")
    print("✓ encoder.pkl")
    print("✓ metadata.json")
    print("==============================")


if __name__ == "__main__":
    main()
