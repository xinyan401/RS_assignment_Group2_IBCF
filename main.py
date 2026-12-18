from pathlib import Path

import pandas as pd

from data_loader import load_ratings, load_movies
from evaluation import split_ratings, run_comparison
from item_based_cf import ItemBasedCF
from visualize import generate_all_charts


# Use the folder containing this file as the project root.
BASE_DIR = Path(__file__).resolve().parent
CSV_DIR = BASE_DIR / "csv"
RESULTS_DIR = BASE_DIR / "results"


def main():
    # Create the results folder automatically if it does not exist.
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("ITEM-BASED COLLABORATIVE FILTERING")
    print("Movie Recommendation System")
    print("=" * 60)

    # 1. Load cleaned MovieLens 100K datasets
    print("\n1. Loading cleaned datasets...")

    ratings = load_ratings(CSV_DIR / "ratings_cleaned.csv")
    movies = load_movies(CSV_DIR / "movies_cleaned.csv")

    num_ratings = len(ratings)
    num_users = ratings["user_id"].nunique()
    num_movies = ratings["movie_id"].nunique()
    sparsity = (1 - num_ratings / (num_users * num_movies)) * 100

    print("Total ratings:", num_ratings)
    print("Total users:", num_users)
    print("Total movies:", num_movies)
    print(f"Rating Matrix Sparsity: {sparsity:.2f}%")

    # 2. Split training and testing data
    print("\n2. Splitting training and testing data...")

    train_data, test_data = split_ratings(
        ratings,
        test_size=0.2,
        random_state=42
    )

    print("Training ratings:", len(train_data))
    print("Testing ratings:", len(test_data))

    # 3. Compare recommendation models
    print("\n3. Evaluating recommendation models...")

    comparison = run_comparison(
        train_data,
        test_data,
        k_values=(5, 10, 20)
    )

    print("\nModel Comparison:")
    print(comparison.to_string(index=False))

    comparison.to_csv(
        RESULTS_DIR / "model_comparison_results.csv",
        index=False
    )

    # 4. Build final model using training data
    print("\n4. Building Item-Item Similarity Matrix...")

    train_matrix = train_data.pivot_table(
        index="user_id",
        columns="movie_id",
        values="rating"
    )

    model = ItemBasedCF(train_matrix)

    print("Similarity matrix shape:", model.item_similarity.shape)

    # Movie title lookup
    movie_lookup = movies.set_index("movie_id")["title"]

    # Save a 10x10 sample of the Item-Item Similarity Matrix with movie titles
    sample_sim = model.item_similarity.iloc[:10, :10].round(4).copy()
    sample_sim.index = sample_sim.index.map(movie_lookup)
    sample_sim.columns = sample_sim.columns.map(movie_lookup)
    sample_sim.index.name = "movie_title"

    sample_sim.to_csv(
        RESULTS_DIR / "item_similarity_matrix_sample.csv"
    )

    # Display sample rating predictions vs actual ratings on the test set
    sample_test = test_data.head(5).copy()
    sample_test["predicted_rating"] = model.predict_all(sample_test, k=10)
    sample_test["predicted_rating"] = sample_test["predicted_rating"].round(3)
    sample_test["movie_title"] = sample_test["movie_id"].map(movie_lookup)

    print("\nSample Rating Predictions (Actual vs. Predicted):")
    print(
        sample_test[
            ["user_id", "movie_title", "rating", "predicted_rating"]
        ].to_string(index=False)
    )

    # 5. Find similar movies (KNN + Cosine Similarity)
    print("\n5. Finding similar movies...")

    target_movie_id = 1
    target_title = movie_lookup.get(target_movie_id, "Unknown")

    similar_movies = model.get_similar_movies(
        target_movie_id,
        k=5
    )

    print("\nMovies similar to:", target_title)

    similar_results = []
    for movie_id, similarity in similar_movies.items():
        title = movie_lookup.get(movie_id, "Unknown")
        print(f"{title} | Similarity: {similarity:.4f}")

        similar_results.append({
            "target_movie": target_title,
            "similar_movie_id": movie_id,
            "similar_movie_title": title,
            "cosine_similarity": round(similarity, 4)
        })

    # Save top K similar movies and their cosine similarity scores to CSV
    pd.DataFrame(similar_results).to_csv(
        RESULTS_DIR / "similar_movies_knn.csv",
        index=False
    )

    # 6. Generate Top-10 recommendations
    print("\n6. Generating Top-10 recommendations...")

    user_id = 1

    # Display movies previously liked by the target user in the training set
    user_history = (
        train_data[train_data["user_id"] == user_id]
        .sort_values(by="rating", ascending=False)
        .head(5)
    )

    print(f"\nTop 5 movies previously liked by User {user_id}:")
    for row in user_history.itertuples(index=False):
        title = movie_lookup.get(row.movie_id, "Unknown")
        print(f"{title} | Actual Rating: {row.rating}")

    recommendations = model.recommend_movies(
        user_id=user_id,
        n=10,
        k=5
    )

    recommendation_results = []

    for movie_id, predicted_rating in recommendations.items():
        title = movie_lookup.get(movie_id, "Unknown")
        recommendation_results.append({
            "movie_id": movie_id,
            "movie_title": title,
            "predicted_rating": round(predicted_rating, 3)
        })

    recommendation_df = pd.DataFrame(recommendation_results)

    print(f"\nRecommendations for User {user_id}:")
    print(recommendation_df.to_string(index=False))

    recommendation_df.to_csv(
        RESULTS_DIR / "top_10_recommendations.csv",
        index=False
    )

    print("\nProject completed successfully!")
    print(f"CSV results saved in: {RESULTS_DIR}")


if __name__ == "__main__":
    main()
    generate_all_charts()
