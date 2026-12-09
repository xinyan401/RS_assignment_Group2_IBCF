
import pandas as pd
from pathlib import Path


def load_ratings(file_path="csv/ratings_cleaned.csv"):
    file = Path(file_path)

    if not file.exists():
        raise FileNotFoundError(f"Ratings file not found: {file}")

    ratings = pd.read_csv(file)

    required = ["user_id", "movie_id", "rating"]

    for col in required:
        if col not in ratings.columns:
            raise ValueError(f"Missing column: {col}")

    return ratings



def load_movies(file_path="csv/movies_cleaned.csv"):

    from pathlib import Path
    import pandas as pd

    file = Path(file_path)

    if not file.exists():
        raise FileNotFoundError(
            f"Movies file not found: {file}"
        )

    movies = pd.read_csv(file)

    # Rename movie_title to title for consistency
    if "movie_title" in movies.columns:
        movies = movies.rename(
            columns={"movie_title": "title"}
        )

    if "movie_id" not in movies.columns:
        raise ValueError(
            "movies_cleaned.csv must contain movie_id"
        )

    if "title" not in movies.columns:
        raise ValueError(
            "Movie title column not found"
        )

    print("\nMovie dataset loaded successfully")
    print("Total movies:", len(movies))
    print(movies[["movie_id", "title"]].head())

    return movies



def create_rating_matrix(ratings):
    return ratings.pivot_table(
        index="user_id",
        columns="movie_id",
        values="rating"
    )


def load_cleaned_matrix(file_path="csv/user_item_matrix_nan.csv"):
    file = Path(file_path)

    if not file.exists():
        raise FileNotFoundError(f"Matrix file not found: {file}")

    matrix = pd.read_csv(file)
    matrix = matrix.set_index("user_id")

    return matrix
