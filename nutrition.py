import pandas as pd
nutrition_df = pd.read_csv("food_names_nutrition.csv")
def get_nutrition(food_name):
    result = nutrition_df[
        nutrition_df["Food_Name"].str.lower()
        == food_name.lower()]
    if not result.empty:
        return result.iloc[0].to_dict()
    return None