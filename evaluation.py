
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error

from item_based_cf import ItemBasedCF


def split_ratings(ratings, test_size=0.2, random_state=42):
    """
    Split ratings into training and testing sets.
    """

    train_data, test_data = train_test_split(
        ratings,
        test_size=test_size,
        random_state=random_state
    )

    return train_data.reset_index(drop=True), test_data.reset_index(drop=True)


def evaluate_model(model, test_data, k=5):
    """
    Evaluate rating prediction using RMSE and MAE.
    """

    predictions = model.predict_all(test_data, k=k)

    results = pd.DataFrame({
        "actual_rating": test_data["rating"].values,
        "predicted_rating": predictions
    })

    # Remove predictions that could not be generated
    results = results.dropna()

    if results.empty:
        return {
            "RMSE": np.nan,
            "MAE": np.nan,
            "coverage": 0.0,
            "predictions": results
        }

    rmse = np.sqrt(
        mean_squared_error(
            results["actual_rating"],
            results["predicted_rating"]
        )
    )

    mae = mean_absolute_error(
        results["actual_rating"],
        results["predicted_rating"]
    )

    coverage = len(results) / len(test_data)

    return {
        "RMSE": rmse,
        "MAE": mae,
        "coverage": coverage,
        "predictions": results
    }


def run_comparison(train_data, test_data, k_values=(5, 10, 20)):
    """
    Compare traditional Item-Based CF with KNN-based IBCF.
    """

    train_matrix = train_data.pivot_table(
        index="user_id",
        columns="movie_id",
        values="rating"
    )

    # Traditional IBCF: use all rated neighbours
    baseline_model = ItemBasedCF(train_matrix)

    baseline_results = evaluate_model(
        baseline_model,
        test_data,
        k=train_matrix.shape[1]
    )

    results = [{
        "Method": "Traditional IBCF",
        "K": "All",
        "RMSE": baseline_results["RMSE"],
        "MAE": baseline_results["MAE"],
        "Coverage": baseline_results["coverage"]
    }]

    # Proposed IBCF: use top K neighbours
    for k in k_values:

        model = ItemBasedCF(train_matrix)

        evaluation = evaluate_model(
            model,
            test_data,
            k=k
        )

        results.append({
            "Method": "KNN-based IBCF",
            "K": k,
            "RMSE": evaluation["RMSE"],
            "MAE": evaluation["MAE"],
            "Coverage": evaluation["coverage"]
        })

    return pd.DataFrame(results)
