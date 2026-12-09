
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity


class ItemBasedCF:

    def __init__(self, rating_matrix):
        """
        Initialize Item-Based Collaborative Filtering.

        rating_matrix:
            Rows = Users
            Columns = Movies
        """

        self.rating_matrix = rating_matrix

        # Missing ratings are filled with 0 for similarity calculation
        filled_matrix = rating_matrix.fillna(0)

        # Transpose: rows become movies, columns become users
        item_user_matrix = filled_matrix.T

        # Calculate Item-Item Cosine Similarity
        similarity = cosine_similarity(item_user_matrix)

        self.item_similarity = pd.DataFrame(
            similarity,
            index=item_user_matrix.index,
            columns=item_user_matrix.index
        )

    def get_similar_movies(self, movie_id, k=5):
        """
        Find the K most similar movies.
        """

        if movie_id not in self.item_similarity.columns:
            raise ValueError(f"Movie ID {movie_id} not found.")

        scores = self.item_similarity[movie_id]

        # Remove the target movie itself
        scores = scores.drop(movie_id)

        # Sort by similarity
        top_movies = scores.sort_values(
            ascending=False
        ).head(k)

        return top_movies

    def predict_rating(self, user_id, movie_id, k=5):
        """
        Predict a user's rating for an unrated movie.

        Uses the ratings of the K most similar movies
        already rated by the user.
        """

        if user_id not in self.rating_matrix.index:
            return np.nan

        if movie_id not in self.item_similarity.columns:
            return np.nan

        user_ratings = self.rating_matrix.loc[user_id].dropna()

        # Do not predict a movie already rated
        if movie_id in user_ratings.index:
            return np.nan

        # Similarity between target movie and other movies
        similarity_scores = self.item_similarity[movie_id]

        # Keep only movies rated by this user
        common_movies = user_ratings.index.intersection(
            similarity_scores.index
        )

        # Keep positive similarities only
        scores = similarity_scores.loc[common_movies]
        scores = scores[scores > 0]

        # Select K nearest neighbours
        top_neighbors = scores.sort_values(
            ascending=False
        ).head(k)

        if len(top_neighbors) == 0:
            return np.nan

        neighbor_ratings = user_ratings.loc[
            top_neighbors.index
        ]

        denominator = top_neighbors.abs().sum()

        if denominator == 0:
            return np.nan

        prediction = (
            top_neighbors * neighbor_ratings
        ).sum() / denominator

        # MovieLens rating range is 1 to 5
        prediction = np.clip(prediction, 1, 5)

        return float(prediction)

    def recommend_movies(self, user_id, n=10, k=5):
        """
        Generate Top-N movie recommendations
        for a particular user.
        """

        if user_id not in self.rating_matrix.index:
            raise ValueError(f"User ID {user_id} not found.")

        # Movies already rated by this user
        rated_movies = self.rating_matrix.loc[
            user_id
        ].dropna().index

        # Movies not yet rated
        unrated_movies = self.rating_matrix.columns.difference(
            rated_movies
        )

        predictions = {}

        for movie_id in unrated_movies:

            predicted_rating = self.predict_rating(
                user_id,
                movie_id,
                k=k
            )

            if not np.isnan(predicted_rating):
                predictions[movie_id] = predicted_rating

        recommendations = pd.Series(
            predictions,
            name="predicted_rating"
        )

        recommendations = recommendations.sort_values(
            ascending=False
        ).head(n)

        return recommendations

    def predict_all(self, test_data, k=5):
        """
        Predict ratings for user-movie pairs in test data.
        """

        predictions = []

        for row in test_data.itertuples(index=False):

            prediction = self.predict_rating(
                row.user_id,
                row.movie_id,
                k=k
            )

            predictions.append(prediction)

        return predictions
