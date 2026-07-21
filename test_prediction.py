from predict import predict_pcos_risk


sample_user = {

    "Age": 1,

    "Weight_kg": 85,

    "Height_ft": 165,

    "Marital_Status": 0,

    "Family_History_PCOS": 1,

    "Menstrual_Irregularity": 1,

    "Hormonal_Imbalance": 1,

    "Hyperandrogenism": 1,

    "Hirsutism": 1,

    "Mental_Health": 1,

    "Conception_Difficulty": 0,

    "Insulin_Resistance": 1,

    "Diabetes": 0,

    "Childhood_Trauma": 0,

    "Cardiovascular_Disease": 0,

    "Diet_Bread_Cereals": 1,

    "Diet_Milk_Products": 1,

    "Diet_Fruits": 1,

    "Diet_Vegetables": 1,

    "Diet_Starchy_Vegetables": 1,

    "Diet_NonStarchy_Vegetables": 1,

    "Diet_Fats": 1,

    "Diet_Sweets": 0,

    "Diet_Fried_Food": 0,

    "Diet_Tea_Coffee": 1,

    "Diet_Multivitamin": 0,

    "Vegetarian": 0,

    "Exercise_Frequency": 1,

    "Exercise_Type": 1,

    "Exercise_Duration": 1,

    "Sleep_Hours": 1,

    "Stress_Level": 1,

    "Smoking": 0,

    "Exercise_Benefit": 1,

    "PCOS_Medication": 0

}


result = predict_pcos_risk(
    sample_user
)


print(result)