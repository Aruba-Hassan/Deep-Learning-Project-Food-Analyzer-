import pandas as pd
recipes_df = pd.read_csv("recipes.csv")
def get_recipe(food_name):
    result = recipes_df[
        recipes_df["Food_Name"].str.lower()
        == food_name.lower()]
    if not result.empty:
        return result.iloc[0].to_dict()
    return None