import pandas as pd

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE

# Load dataset

df = pd.read_csv("data/Cleaned-Data.csv")


# Separate features

X = df.drop("PCOS", axis=1)

# -----------------------------------
# Prepare target variable
# -----------------------------------

y = df["PCOS"].copy()

# Clean text
y = (
    y.astype(str)
    .str.strip()
    .str.lower()
)


# Convert labels
y = y.map(
    {
        "no": 0,
        "yes": 1
    }
)


# Remove rows without a clear PCOS label

valid_rows = y.notna()


X = X[valid_rows]

y = y[valid_rows]


print("\nTarget values after cleaning:")
print(y.value_counts())

print("\nMissing target values:")
print(y.isna().sum())

print("\n===== AFTER TARGET ENCODING =====")
print(y.value_counts(dropna=False))

print("\nMissing values in y:")
print(y.isna().sum())


print("\nTarget values:")
print(y.value_counts())

print("\nMissing target values:")
print(y.isna().sum())


from sklearn.preprocessing import LabelEncoder

# -----------------------------------
# Encode all text columns
# -----------------------------------

X_encoded = X.copy()

for column in X_encoded.columns:

    # Check if column contains text
    if X_encoded[column].dtype == "object" or X_encoded[column].dtype == "string":

        encoder = LabelEncoder()

        X_encoded[column] = encoder.fit_transform(
            X_encoded[column].astype(str)
        )


# Verify encoding worked

print("\nData types after encoding:")
print(X_encoded.dtypes)


# Check if any text remains

print("\nRemaining text columns:")

print(
    X_encoded.select_dtypes(
        include=["object", "string"]
    ).columns
)


# Split data
print("\n===== BEFORE SPLIT =====")

print("X shape:", X_encoded.shape)

print("y shape:", y.shape)

print("Missing y:")
print(y.isna().sum())

X_train, X_test, y_train, y_test = train_test_split(
    X_encoded,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
# -----------------------------------
# Balance training data using SMOTE
# -----------------------------------

smote = SMOTE(
    random_state=42
)

X_train_balanced, y_train_balanced = smote.fit_resample(
    X_train,
    y_train
)


print("\nBefore SMOTE:")
print(y_train.value_counts())


print("\nAfter SMOTE:")
print(y_train_balanced.value_counts())

print("\nChecking y values")

print("Training labels:")
print(y_train.value_counts(dropna=False))

print("\nTesting labels:")
print(y_test.value_counts(dropna=False))

print("\nMissing y_train:")
print(y_train.isna().sum())

print("\nMissing y_test:")
print(y_test.isna().sum())


print(X_train.shape)
print(X_test.shape)

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


# -----------------------------------
# Train Random Forest Model
# -----------------------------------

model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    class_weight="balanced"
)


model.fit(
    X_train_balanced,
    y_train_balanced
)


# -----------------------------------
# Test Model
# -----------------------------------

y_pred = model.predict(X_test)


accuracy = accuracy_score(
    y_test,
    y_pred
)


print("\nModel Accuracy:")
print(accuracy)


print("\nClassification Report:")
print(
    classification_report(
        y_test,
        y_pred
    )
)


print("\nConfusion Matrix:")
print(
    confusion_matrix(
        y_test,
        y_pred
    )
)

# -----------------------------------
# Feature Importance
# -----------------------------------

importance_df = pd.DataFrame({

    "Feature": X_encoded.columns,

    "Importance": model.feature_importances_

})


importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)


print("\nTop Features Influencing PCOS Prediction:")

print(
    importance_df.head(10)
)


import joblib


# Save trained model

joblib.dump(
    model,
    "pcos_risk_model.pkl"
)


# Save feature order

joblib.dump(
    X_encoded.columns.tolist(),
    "model_features.pkl"
)


print("\nModel saved successfully!")

joblib.dump(
    importance_df,
    "feature_importance.pkl"
)