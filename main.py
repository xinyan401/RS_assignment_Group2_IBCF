
import pandas as pd

from data_loader import load_ratings, load_movies
from evaluation import split_ratings, run_comparison
from item_based_cf import ItemBasedCF


def main():

    print("=" * 60)
    print("ITEM-BASED COLLABORATIVE FILTERING")
    print("Movie Recommendation System")
    print("=" * 60)

    # 1. Load cleaned MovieLens 100K datasets
    print("\n1. Loading cleaned datasets...")

    ratings = load_ratings("csv/ratings_cleaned.csv")
    movies = load_movies("csv/movies_cleaned.csv")

    print("Total ratings:", len(ratings))
    print("Total users:", ratings["user_id"].nunique())
    print("Total movies:", ratings["movie_id"].nunique())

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
        "model_comparison_results.csv",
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

    print("Similarity matrix shape:",
          model.item_similarity.shape)

    # Movie title lookup
    movie_lookup = movies.set_index("movie_id")["title"]

    # 5. Find similar movies
    print("\n5. Finding similar movies...")

    target_movie_id = 1

    similar_movies = model.get_similar_movies(
        target_movie_id,
        k=5
    )

    print("\nMovies similar to:",
          movie_lookup.get(target_movie_id, "Unknown"))

    for movie_id, similarity in similar_movies.items():

        title = movie_lookup.get(movie_id, "Unknown")

        print(f"{title} | Similarity: {similarity:.4f}")

    # 6. Generate Top-10 recommendations
    print("\n6. Generating Top-10 recommendations...")

    user_id = 1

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
        "top_10_recommendations.csv",
        index=False
    )

    print("\nProject completed successfully!")
    print("Results saved to CSV files.")


if __name__ == "__main__":
    main()
