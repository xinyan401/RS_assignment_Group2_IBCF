from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


# Use the folder containing this file as the project root.
BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"


def shorten_title(title, max_len=22):
    """Shorten long movie titles for clean chart labels."""
    title = str(title)
    if len(title) > max_len:
        return title[: max_len - 3] + "..."
    return title


def plot_similarity_heatmap(
    csv_path=RESULTS_DIR / "item_similarity_matrix_sample.csv",
    output_path=RESULTS_DIR / "item_similarity_heatmap.png"
):
    """Generate a 10x10 Item-Item Cosine Similarity Heatmap."""
    sim_df = pd.read_csv(csv_path, index_col=0)

    short_labels = [shorten_title(t) for t in sim_df.index]
    values = sim_df.values

    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(values, cmap="Blues", vmin=0, vmax=1)

    # Set axis labels
    ax.set_xticks(np.arange(len(short_labels)))
    ax.set_yticks(np.arange(len(short_labels)))
    ax.set_xticklabels(short_labels, rotation=45, ha="right", fontsize=9)
    ax.set_yticklabels(short_labels, fontsize=9)

    # Annotate each cell with its similarity score
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            val = values[i, j]
            text_color = "white" if val > 0.6 else "black"
            ax.text(
                j, i, f"{val:.2f}",
                ha="center", va="center",
                color=text_color, fontsize=8
            )

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Cosine Similarity", fontsize=10)

    ax.set_title(
        "Item-Item Cosine Similarity Matrix (10x10 Sample)",
        fontsize=13,
        pad=14
    )
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {output_path}")



def plot_model_comparison(
    csv_path=RESULTS_DIR / "model_comparison_results.csv",
    output_path=RESULTS_DIR / "model_comparison_chart.png"
):
    """Generate a grouped bar chart comparing RMSE and MAE across models."""

    df = pd.read_csv(csv_path)

    # Remove leading and trailing spaces from column names
    df.columns = df.columns.str.strip()

    # Generate labels for each model
    labels = []

    for method, k in zip(df["Method"], df["K"]):
        if "Traditional" in str(method):
            labels.append(f"Traditional\n(K={k})")
        else:
            labels.append(f"KNN-IBCF\n(K={k})")

    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 5))

    bars_rmse = ax.bar(
        x - width / 2,
        df["RMSE"],
        width,
        label="RMSE",
        color="#2b5c8f"
    )

    bars_mae = ax.bar(
        x + width / 2,
        df["MAE"],
        width,
        label="MAE",
        color="#e07a5f"
    )

    # Add exact values on top of each bar
    for bar in bars_rmse:
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            height + 0.006,
            f"{height:.4f}",
            ha="center",
            va="bottom",
            fontsize=9
        )

    for bar in bars_mae:
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            height + 0.006,
            f"{height:.4f}",
            ha="center",
            va="bottom",
            fontsize=9
        )

    ax.set_ylabel("Error (Lower is Better)", fontsize=11)

    ax.set_title(
        "Model Performance Comparison: RMSE vs. MAE (MovieLens 100K)",
        fontsize=12,
        pad=12
    )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylim(0.65, 1.08)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.legend()

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Saved: {output_path}")


def plot_similar_movies(
    csv_path=RESULTS_DIR / "similar_movies_knn.csv",
    output_path=RESULTS_DIR / "similar_movies_knn.png"
):
    """Generate a horizontal bar chart for Top-K similar movies."""
    df = pd.read_csv(csv_path)
    target_movie = df["target_movie"].iloc[0]

    # Reverse order so the most similar movie appears at the top
    df_sorted = df.iloc[::-1]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    bars = ax.barh(
        df_sorted["similar_movie_title"],
        df_sorted["cosine_similarity"],
        color="#4a90d9",
        height=0.55
    )

    for bar in bars:
        width = bar.get_width()
        ax.text(
            width + 0.008,
            bar.get_y() + bar.get_height() / 2,
            f"{width:.4f}",
            va="center",
            ha="left",
            fontsize=9
        )

    ax.set_xlabel("Cosine Similarity Score", fontsize=10)
    ax.set_title(
        f"Top-5 Movies Most Similar to '{target_movie}' (KNN)",
        fontsize=12,
        pad=12
    )
    ax.set_xlim(0, max(df["cosine_similarity"]) + 0.12)
    ax.grid(axis="x", linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {output_path}")


def generate_all_charts():
    """Generate all charts using CSV files stored in the results folder."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    plot_similarity_heatmap()
    plot_model_comparison()
    plot_similar_movies()

    print("All charts generated successfully!")


if __name__ == "__main__":
    generate_all_charts()
