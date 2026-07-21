import joblib
import pandas as pd


# Load trained files

model = joblib.load(
    "pcos_risk_model.pkl"
)


features = joblib.load(
    "model_features.pkl"
)


importance_df = joblib.load(
    "feature_importance.pkl"
)



def predict_pcos_risk(user_data):

    """
    Takes user information
    Returns risk score and explanation
    """


    # Convert input into dataframe

    input_df = pd.DataFrame(
        [user_data]
    )


    # Ensure correct feature order

    input_df = input_df[
        features
    ]


    # Prediction probability

    probability = model.predict_proba(
        input_df
    )[0][1]


    risk_score = float(
    round(probability * 100, 1)
    )


    # Find important contributing factors

    explanations = []


    for feature in importance_df.head(10)["Feature"]:

        if feature in user_data:

            value = user_data[feature]


            if value == 1:

                explanations.append(
                    feature
                )


    return {

        "risk_score": risk_score,

        "important_factors": explanations

    }