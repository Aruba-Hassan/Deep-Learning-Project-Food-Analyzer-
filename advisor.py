def get_advice(nutrition):
    advice = []
    if nutrition["Diabetes_Suitable"] == "No":
        advice.append(
            "Not recommended for diabetic patients."
        )
    if nutrition["WeightLoss_Suitable"] == "No":
        advice.append(
            "Not suitable for weight loss diets."
        )
    if nutrition["Hypertension_Suitable"] == "No":
        advice.append(
            "People with hypertension should avoid it."
        )
    if len(advice) == 0:
        advice.append(
            "This food can be consumed in moderation."
        )
    return advice