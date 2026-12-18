# Item-Based Collaborative Filtering Movie Recommendation System

## 1. Project Overview

This project implements an **Item-Based Collaborative Filtering (IBCF)** movie recommendation system using the **MovieLens 100K dataset**.

The system recommends movies by identifying similarities between movies based on users' rating patterns. It uses **Cosine Similarity** to calculate item-item similarities and **K-Nearest Neighbours (KNN)** to identify similar movies and predict missing ratings.

The project also compares Traditional Item-Based Collaborative Filtering with KNN-based IBCF using RMSE, MAE, and Coverage.

## 2. Objectives

The main objectives of this project are:

- Construct a User-Item Rating Matrix using MovieLens 100K.
- Calculate movie similarities using Cosine Similarity.
- Generate an Item-Item Similarity Matrix.
- Identify the K most similar movies using KNN.
- Predict missing movie ratings based on similar movies.
- Generate personalised Top-N movie recommendations.
- Compare model performance using RMSE, MAE, and Coverage.

## 3. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Pandas | Data loading and manipulation |
| NumPy | Numerical computations |
| Scikit-learn | Cosine Similarity, train-test splitting and evaluation metrics |
| SciPy | Scientific computing dependency |
| Matplotlib | Data visualisation |

## 4. Project Structure

```text
RS_assignment_Group2_IBCF/
│
├── csv/
│   ├── ratings_cleaned.csv
│   ├── movies_cleaned.csv
│   ├── users_cleaned.csv
│   ├── user_item_matrix_nan.csv
│   └── user_item_matrix_zero.csv
│
├── results/
│   ├── item_similarity_heatmap.png
│   ├── item_similarity_matrix_sample.csv
│   ├── model_comparison_chart.png
│   ├── model_comparison_results.csv
│   ├── similar_movies_knn.csv
│   ├── similar_movies_knn.png
│   └── top_10_recommendations.csv
│
├── check_data.py
├── data_loader.py
├── evaluation.py
├── item_based_cf.py
├── main.py
├── visualize.py
├── requirements.txt
└── README.md
```

## 5. Python File Descriptions

| File | Description |
|---|---|
| `check_data.py` | Checks the dataset information, including the number of ratings, users, movies, matrix dimensions and missing values. |
| `data_loader.py` | Loads the cleaned ratings and movie datasets and constructs the User-Item Rating Matrix. |
| `item_based_cf.py` | Implements the Item-Based Collaborative Filtering model, Cosine Similarity calculation, KNN neighbour selection, rating prediction and Top-N recommendations. |
| `evaluation.py` | Splits the ratings into training and testing sets and evaluates model performance using RMSE, MAE and Coverage. It also compares Traditional IBCF with KNN-based IBCF. |
| `visualize.py` | Generates charts, including the item similarity heatmap, model comparison chart and similar movies chart. |
| `main.py` | Coordinates the complete recommendation system workflow, from dataset loading to model evaluation and recommendation generation. |

## 6. Recommendation System Workflow

The system follows these main steps:

1. Load the cleaned MovieLens 100K datasets.
2. Split the ratings into training and testing sets using an 80:20 ratio.
3. Construct the User-Item Rating Matrix using the training data.
4. Calculate item-item similarities using Cosine Similarity.
5. Identify similar movies using K-Nearest Neighbours.
6. Predict missing ratings using similarity-weighted ratings from neighbouring movies.
7. Generate personalised Top-10 movie recommendations.
8. Evaluate and compare the recommendation models using RMSE, MAE and Coverage.
9. Generate CSV files and visualisation charts.

## 7. Installation and Setup

### Prerequisites

- Python 3.9 or above
- Visual Studio Code or another Python IDE

### Step 1: Clone the Repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
```

Navigate into the project folder:

```bash
cd RS_assignment_Group2_IBCF
```

### Step 2: Create a Virtual Environment (Optional)

```bash
python -m venv .venv
```

Activate the environment on Windows:

```bash
.venv\Scripts\activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

## 8. Dataset Preparation

This project uses the cleaned MovieLens 100K dataset.

Before running the program, make sure the following files are available inside the `csv/` directory:

- `ratings_cleaned.csv`
- `movies_cleaned.csv`

The ratings file must contain the following columns:

- `user_id`
- `movie_id`
- `rating`

The movies file must contain:

- `movie_id`
- `movie_title` or `title`

The project uses these cleaned CSV files as input data.

## 9. Running the Project

To execute the complete recommendation system, run:

```bash
python main.py
```

The program will:

- Load the cleaned datasets.
- Split the ratings into training and testing sets.
- Build the Item-Item Similarity Matrix.
- Compare Traditional IBCF and KNN-based IBCF with K = 5, 10 and 20.
- Display similar movies.
- Generate Top-10 recommendations for the selected user.
- Save the experimental results as CSV files.
- Generate visualisation charts.

To check the dataset information separately, run:

```bash
python check_data.py
```

## 10. Generated Outputs

The system generates the following outputs:

| Output File | Description |
|---|---|
| `model_comparison_results.csv` | Stores RMSE, MAE and Coverage results for different model configurations. |
| `top_10_recommendations.csv` | Contains the Top-10 recommended movies and their predicted ratings. |
| `similar_movies_knn.csv` | Stores the most similar movies and their Cosine Similarity scores. |
| `item_similarity_matrix_sample.csv` | Contains a 10 × 10 sample of the Item-Item Similarity Matrix. |
| `model_comparison_chart.png` | Visualises the comparison of RMSE and MAE across models. |
| `item_similarity_heatmap.png` | Displays the item-item similarity patterns. |
| `similar_movies_knn.png` | Visualises the most similar movies identified by KNN. |

## 11. Model Evaluation

The recommendation models are evaluated using the following metrics:

- **RMSE (Root Mean Square Error):** Measures the average magnitude of prediction errors, with larger errors receiving greater penalties.
- **MAE (Mean Absolute Error):** Measures the average absolute difference between actual and predicted ratings.
- **Coverage:** Measures the proportion of test ratings for which the model successfully generates predictions.

The project compares:

- Traditional Item-Based Collaborative Filtering.
- KNN-based Item-Based Collaborative Filtering with K = 5.
- KNN-based Item-Based Collaborative Filtering with K = 10.
- KNN-based Item-Based Collaborative Filtering with K = 20.

## 12. Notes

- The similarity matrix is constructed using the training data to avoid using test ratings during model training.
- Missing ratings are filled with zero when calculating Cosine Similarity.
- Only positive similarity scores are considered when selecting neighbouring movies for rating prediction.
- Predicted ratings are restricted to the MovieLens rating range of 1 to 5.
- The Top-N recommendation output is generated for the selected user in `main.py`.

## 13. Project Information

**Project:** Group 2 – Item-Based Collaborative Filtering for Movie Recommendation

**Dataset:** MovieLens 100K

**Approach:** Item-Based Collaborative Filtering using Cosine Similarity and K-Nearest Neighbours (KNN)