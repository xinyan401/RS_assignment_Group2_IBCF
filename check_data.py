
import pandas as pd

ratings = pd.read_csv("csv/ratings_cleaned.csv")
matrix = pd.read_csv("csv/user_item_matrix_nan.csv")

print("Total ratings:", len(ratings))
print("Total users:", ratings["user_id"].nunique())
print("Total movies:", ratings["movie_id"].nunique())

print("Matrix shape:", matrix.shape)
print("Missing values:", matrix.isna().sum().sum())
