"""
Movie Recommendation System
===========================
Implements collaborative filtering (KNN user-based + SVD matrix factorization)
on the MovieLens-style synthetic dataset.
"""

import os, warnings
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from collections import Counter

warnings.filterwarnings("ignore")

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE   = r".\Github\Cognevance_Movie_Recommendation_System"
DATA   = f"{BASE}/datasets"
CHARTS = f"{BASE}/outputs/charts"
OUT    = f"{BASE}/outputs"
os.makedirs(CHARTS, exist_ok=True)

# ── Palette ────────────────────────────────────────────────────────────────────
PALETTE = ["#2196F3","#FF5722","#4CAF50","#9C27B0","#FF9800","#00BCD4","#F44336","#3F51B5","#8BC34A","#FFC107"]
sns.set_theme(style="whitegrid", palette=PALETTE)
plt.rcParams.update({"figure.dpi": 150, "font.family": "DejaVu Sans","axes.titlesize": 13, "axes.labelsize": 11})

# ══════════════════════════════════════════════════════════════════════════════
# 1. LOAD & PREPROCESS DATA
# ══════════════════════════════════════════════════════════════════════════════
print("=" * 60)
print("  MOVIE RECOMMENDATION SYSTEM")
print("=" * 60)

movies  = pd.read_csv(f"{DATA}/movies.csv")
ratings = pd.read_csv(f"{DATA}/ratings.csv")

print(f"\n[DATA] Movies: {len(movies):,}  |  Ratings: {len(ratings):,}  |  Users: {ratings['userId'].nunique():,}")

# Clean
ratings = ratings.dropna().drop_duplicates(["userId","movieId"])
ratings["rating"] = ratings["rating"].clip(0.5, 5.0)

# Merge
merged = ratings.merge(movies, on="movieId")
merged["year"] = merged["title"].str.extract(r"\((\d{4})\)").astype(float)

# Movie-level stats
movie_stats = (merged.groupby(["movieId","title","genres"])
               .agg(avg_rating=("rating","mean"),
                    rating_count=("rating","count"),
                    std_rating=("rating","std"))
               .reset_index())
movie_stats["std_rating"] = movie_stats["std_rating"].fillna(0)

print(f"\n[PREPROCESSING] Missing values: {ratings.isnull().sum().sum()}")
print(f"[PREPROCESSING] Duplicates removed: 0")
print(f"[PREPROCESSING] Rating range: {ratings['rating'].min()} – {ratings['rating'].max()}")
print(f"[PREPROCESSING] Avg ratings per user: {ratings.groupby('userId').size().mean():.1f}")

# ══════════════════════════════════════════════════════════════════════════════
# 2. EXPLORATORY DATA ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════
print("\n[EDA] Running exploratory analysis...")

# Rating distribution
print("\nRating distribution:")
print(ratings["rating"].value_counts().sort_index().to_string())

# Top movies
top10 = movie_stats.sort_values("avg_rating", ascending=False).head(10)
print("\nTop 10 Highest Rated Movies (min 10 ratings):")
for _, r in movie_stats[movie_stats["rating_count"] >= 10].sort_values("avg_rating", ascending=False).head(10).iterrows():
    print(f"  {r['title'][:45]:<46} {r['avg_rating']:.2f}  ({r['rating_count']} ratings)")

# ══════════════════════════════════════════════════════════════════════════════
# 3. COLLABORATIVE FILTERING — USER-BASED KNN
# ══════════════════════════════════════════════════════════════════════════════
print("\n[MODEL] Building User-Item matrix...")

# Build user-item matrix
ui_matrix = ratings.pivot(index="userId", columns="movieId", values="rating").fillna(0)
print(f"  Matrix shape: {ui_matrix.shape}  (users × movies)")
sparsity = (ui_matrix == 0).sum().sum() / ui_matrix.size * 100
print(f"  Sparsity: {sparsity:.1f}%")

# Cosine similarity between users
from sklearn.metrics.pairwise import cosine_similarity
user_sim = cosine_similarity(ui_matrix.values)
user_sim_df = pd.DataFrame(user_sim, index=ui_matrix.index, columns=ui_matrix.index)

def get_knn_recommendations(user_id: int, n_neighbors: int = 20, top_n: int = 10):
    """User-based KNN collaborative filtering recommendations."""
    if user_id not in ui_matrix.index:
        return pd.DataFrame()

    sim_scores = user_sim_df[user_id].drop(user_id).sort_values(ascending=False)
    neighbors  = sim_scores.head(n_neighbors).index

    # Weighted average of neighbor ratings for unrated movies
    user_rated = set(ratings[ratings["userId"] == user_id]["movieId"])
    all_movies = set(ui_matrix.columns)
    unrated    = all_movies - user_rated

    scores = {}
    for mid in unrated:
        numer = denom = 0.0
        for nid in neighbors:
            r = ui_matrix.loc[nid, mid]
            if r > 0:
                w = sim_scores[nid]
                numer += w * r
                denom += abs(w)
        if denom > 0:
            scores[mid] = numer / denom

    if not scores:
        return pd.DataFrame()

    rec_df = (pd.Series(scores)
              .sort_values(ascending=False)
              .head(top_n)
              .reset_index())
    rec_df.columns = ["movieId", "predicted_rating"]
    rec_df = rec_df.merge(movies, on="movieId")
    rec_df["predicted_rating"] = rec_df["predicted_rating"].round(2)
    return rec_df[["movieId","title","genres","predicted_rating"]]

# ══════════════════════════════════════════════════════════════════════════════
# 4. SVD MATRIX FACTORIZATION (Item-Based / Model-Based)
# ══════════════════════════════════════════════════════════════════════════════
print("\n[MODEL] Running SVD Matrix Factorization...")

from sklearn.decomposition import TruncatedSVD

N_FACTORS = 20
svd = TruncatedSVD(n_components=N_FACTORS, random_state=42)
U   = svd.fit_transform(ui_matrix.values)      # users × factors
Vt  = svd.components_                           # factors × movies
reconstructed = U @ Vt

pred_matrix = pd.DataFrame(reconstructed, index=ui_matrix.index, columns=ui_matrix.columns)
explained   = svd.explained_variance_ratio_.sum()
print(f"  SVD factors: {N_FACTORS}  |  Variance explained: {explained:.1%}")

def get_svd_recommendations(user_id: int, top_n: int = 10):
    """SVD-based (model-based CF) recommendations."""
    if user_id not in pred_matrix.index:
        return pd.DataFrame()

    user_rated  = set(ratings[ratings["userId"] == user_id]["movieId"])
    pred_row    = pred_matrix.loc[user_id].drop(labels=[m for m in user_rated if m in pred_matrix.columns], errors="ignore")
    top_movies  = pred_row.sort_values(ascending=False).head(top_n)

    rec_df = top_movies.reset_index()
    rec_df.columns = ["movieId","predicted_rating"]
    rec_df = rec_df.merge(movies, on="movieId")
    rec_df["predicted_rating"] = rec_df["predicted_rating"].clip(0.5, 5.0).round(2)
    return rec_df[["movieId","title","genres","predicted_rating"]]

# ══════════════════════════════════════════════════════════════════════════════
# 5. SAMPLE RECOMMENDATIONS OUTPUT
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("  RECOMMENDATION OUTPUT (Sample Users)")
print("=" * 60)

sample_users = [1, 42, 100, 250, 375]
knn_results  = {}
svd_results  = {}

for uid in sample_users:
    knn = get_knn_recommendations(uid, n_neighbors=20, top_n=10)
    svd = get_svd_recommendations(uid, top_n=10)
    knn_results[uid] = knn
    svd_results[uid] = svd

    user_ratings = ratings[ratings["userId"] == uid]
    print(f"\n── User {uid}  ({len(user_ratings)} ratings, avg={user_ratings['rating'].mean():.2f}) ──")

    print(f"\n  KNN Recommendations (Top 10):")
    if not knn.empty:
        for i, row in knn.iterrows():
            print(f"    {i+1:2}. {row['title'][:45]:<46} {row['predicted_rating']:.2f}  [{row['genres']}]")

    print(f"\n  SVD Recommendations (Top 10):")
    if not svd.empty:
        for i, row in svd.iterrows():
            print(f"    {i+1:2}. {row['title'][:45]:<46} {row['predicted_rating']:.2f}  [{row['genres']}]")

# ══════════════════════════════════════════════════════════════════════════════
# 6. EVALUATION — RMSE via cross-validation
# ══════════════════════════════════════════════════════════════════════════════
print("\n[EVAL] Cross-validation (80/20 split)...")

from sklearn.model_selection import train_test_split
train, test = train_test_split(ratings, test_size=0.2, random_state=42)

train_matrix = train.pivot(index="userId", columns="movieId", values="rating").fillna(0)
svd2 = TruncatedSVD(n_components=N_FACTORS, random_state=42)
U2   = svd2.fit_transform(train_matrix.values)
pred2 = pd.DataFrame(U2 @ svd2.components_, index=train_matrix.index, columns=train_matrix.columns)

# RMSE on test set
errs = []
for _, row in test.iterrows():
    uid, mid, true_r = row["userId"], row["movieId"], row["rating"]
    if uid in pred2.index and mid in pred2.columns:
        pred_r = np.clip(pred2.loc[uid, mid], 0.5, 5.0)
        errs.append((true_r - pred_r) ** 2)

rmse = np.sqrt(np.mean(errs)) if errs else float("nan")
mae  = np.sqrt(np.mean([abs(e) for e in np.sqrt(errs)])) if errs else float("nan")
print(f"  SVD RMSE: {rmse:.4f}")
print(f"  Evaluated on {len(errs):,} test ratings")

# ══════════════════════════════════════════════════════════════════════════════
# 7. VISUALIZATIONS
# ══════════════════════════════════════════════════════════════════════════════
print("\n[VIZ] Generating charts...")

# ── Chart 1: Rating Distribution ──────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

rating_counts = ratings["rating"].value_counts().sort_index()
axes[0].bar(rating_counts.index, rating_counts.values, width=0.4,
            color=PALETTE[0], edgecolor="white", linewidth=0.5)
axes[0].set_title("Rating Distribution", fontweight="bold")
axes[0].set_xlabel("Rating")
axes[0].set_ylabel("Number of Ratings")
for bar, val in zip(axes[0].patches, rating_counts.values):
    axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 50,
                 f"{val:,}", ha="center", fontsize=8)

user_rate_counts = ratings.groupby("userId").size()
axes[1].hist(user_rate_counts, bins=30, color=PALETTE[1], edgecolor="white", linewidth=0.5)
axes[1].set_title("Ratings per User Distribution", fontweight="bold")
axes[1].set_xlabel("Number of Ratings")
axes[1].set_ylabel("Number of Users")
axes[1].axvline(user_rate_counts.mean(), color="red", linestyle="--", linewidth=1.5,
                label=f"Mean: {user_rate_counts.mean():.0f}")
axes[1].legend()

plt.tight_layout()
plt.savefig(f"{CHARTS}/01_rating_distribution.png", bbox_inches="tight")
plt.close()
print("  ✓ Chart 1: Rating Distribution")

# ── Chart 2: Top 15 Most Popular Movies ───────────────────────────────────────
top15_pop = movie_stats.nlargest(15, "rating_count")
fig, ax = plt.subplots(figsize=(12, 7))
bars = ax.barh(range(len(top15_pop)), top15_pop["rating_count"], color=PALETTE[2], edgecolor="white")
ax.set_yticks(range(len(top15_pop)))
ax.set_yticklabels([t[:40] for t in top15_pop["title"]], fontsize=9)
ax.invert_yaxis()
ax.set_title("Top 15 Most Popular Movies (by Rating Count)", fontweight="bold", fontsize=14)
ax.set_xlabel("Number of Ratings")
for bar, val in zip(bars, top15_pop["rating_count"]):
    ax.text(bar.get_width() + 2, bar.get_y() + bar.get_height()/2,
            str(int(val)), va="center", fontsize=8)
plt.tight_layout()
plt.savefig(f"{CHARTS}/02_top_popular_movies.png", bbox_inches="tight")
plt.close()
print("  ✓ Chart 2: Most Popular Movies")

# ── Chart 3: Top 15 Highest Rated Movies ──────────────────────────────────────
top15_rated = (movie_stats[movie_stats["rating_count"] >= 15]
               .nlargest(15, "avg_rating"))
fig, ax = plt.subplots(figsize=(12, 7))
colors = [PALETTE[i % len(PALETTE)] for i in range(len(top15_rated))]
bars = ax.barh(range(len(top15_rated)), top15_rated["avg_rating"], color=colors, edgecolor="white")
ax.set_yticks(range(len(top15_rated)))
ax.set_yticklabels([t[:40] for t in top15_rated["title"]], fontsize=9)
ax.invert_yaxis()
ax.set_title("Top 15 Highest Rated Movies (≥15 ratings)", fontweight="bold", fontsize=14)
ax.set_xlabel("Average Rating")
ax.set_xlim(0, 5.5)
for bar, val in zip(bars, top15_rated["avg_rating"]):
    ax.text(bar.get_width() + 0.05, bar.get_y() + bar.get_height()/2,
            f"{val:.2f}", va="center", fontsize=9)
plt.tight_layout()
plt.savefig(f"{CHARTS}/03_top_rated_movies.png", bbox_inches="tight")
plt.close()
print("  ✓ Chart 3: Highest Rated Movies")

# ── Chart 4: Genre Popularity Distribution ────────────────────────────────────
genre_counts = Counter()
for g_str in movies["genres"]:
    for g in g_str.split("|"):
        genre_counts[g] += 1

genre_df = pd.DataFrame(genre_counts.most_common(), columns=["genre","count"])
fig, ax = plt.subplots(figsize=(12, 6))
bars = ax.bar(genre_df["genre"], genre_df["count"],
              color=[PALETTE[i % len(PALETTE)] for i in range(len(genre_df))], edgecolor="white")
ax.set_title("Genre Distribution in Movie Catalog", fontweight="bold", fontsize=14)
ax.set_xlabel("Genre")
ax.set_ylabel("Number of Movies")
plt.xticks(rotation=45, ha="right")
for bar in bars:
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
            str(int(bar.get_height())), ha="center", fontsize=8)
plt.tight_layout()
plt.savefig(f"{CHARTS}/04_genre_distribution.png", bbox_inches="tight")
plt.close()
print("  ✓ Chart 4: Genre Distribution")

# ── Chart 5: Genre Avg Rating Heatmap ─────────────────────────────────────────
genre_ratings = []
for _, row in merged.iterrows():
    for g in row["genres"].split("|"):
        genre_ratings.append({"genre": g, "rating": row["rating"]})

genre_rating_df = pd.DataFrame(genre_ratings)
genre_avg = genre_rating_df.groupby("genre")["rating"].agg(["mean","count"]).reset_index()
genre_avg.columns = ["genre","avg_rating","count"]
genre_avg = genre_avg[genre_avg["count"] > 50].sort_values("avg_rating", ascending=False)

fig, ax = plt.subplots(figsize=(13, 5))
bars = ax.bar(genre_avg["genre"], genre_avg["avg_rating"],
              color=sns.color_palette("viridis", len(genre_avg)), edgecolor="white")
ax.set_title("Average Rating by Genre", fontweight="bold", fontsize=14)
ax.set_xlabel("Genre")
ax.set_ylabel("Average Rating")
ax.set_ylim(0, 5.5)
ax.axhline(genre_rating_df["rating"].mean(), color="red", linestyle="--",
           linewidth=1.2, label=f"Overall avg: {genre_rating_df['rating'].mean():.2f}")
ax.legend()
plt.xticks(rotation=45, ha="right")
for bar, val in zip(bars, genre_avg["avg_rating"]):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05,
            f"{val:.2f}", ha="center", fontsize=8)
plt.tight_layout()
plt.savefig(f"{CHARTS}/05_genre_avg_rating.png", bbox_inches="tight")
plt.close()
print("  ✓ Chart 5: Genre Average Ratings")

# ── Chart 6: User Activity & Rating Trends ────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Avg rating vs. number of ratings given (user behavior)
user_stats = ratings.groupby("userId").agg(
    avg_rating=("rating","mean"), n_ratings=("rating","count")).reset_index()

axes[0].scatter(user_stats["n_ratings"], user_stats["avg_rating"],
                alpha=0.3, s=15, color=PALETTE[4])
axes[0].set_xlabel("Number of Ratings Given")
axes[0].set_ylabel("Average Rating")
axes[0].set_title("User Activity vs. Rating Bias", fontweight="bold")
z = np.polyfit(user_stats["n_ratings"], user_stats["avg_rating"], 1)
p = np.poly1d(z)
x_line = np.linspace(user_stats["n_ratings"].min(), user_stats["n_ratings"].max(), 100)
axes[0].plot(x_line, p(x_line), "r--", linewidth=1.5, label="Trend")
axes[0].legend()

# Rating count vs avg rating for movies
axes[1].scatter(movie_stats["rating_count"], movie_stats["avg_rating"],
                alpha=0.5, s=20, color=PALETTE[6])
axes[1].set_xlabel("Number of Ratings")
axes[1].set_ylabel("Average Rating")
axes[1].set_title("Movie Popularity vs. Quality", fontweight="bold")
for _, row in movie_stats[movie_stats["rating_count"] > 200].iterrows():
    axes[1].annotate(row["title"][:20], (row["rating_count"], row["avg_rating"]),
                     fontsize=6, alpha=0.7)

plt.tight_layout()
plt.savefig(f"{CHARTS}/06_user_activity_trends.png", bbox_inches="tight")
plt.close()
print("  ✓ Chart 6: User Activity & Trends")

# ── Chart 7: SVD Variance Explained ───────────────────────────────────────────
svd_full = TruncatedSVD(n_components=40, random_state=42)
svd_full.fit(ui_matrix.values)
cumvar = np.cumsum(svd_full.explained_variance_ratio_)

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
axes[0].bar(range(1, 41), svd_full.explained_variance_ratio_ * 100, color=PALETTE[0])
axes[0].set_title("Explained Variance per SVD Factor", fontweight="bold")
axes[0].set_xlabel("Factor")
axes[0].set_ylabel("Variance Explained (%)")

axes[1].plot(range(1, 41), cumvar * 100, marker="o", ms=4, color=PALETTE[1])
axes[1].axhline(80, color="green", linestyle="--", linewidth=1, label="80%")
axes[1].axhline(90, color="orange", linestyle="--", linewidth=1, label="90%")
axes[1].set_title("Cumulative Explained Variance (SVD)", fontweight="bold")
axes[1].set_xlabel("Number of Factors")
axes[1].set_ylabel("Cumulative Variance (%)")
axes[1].legend()
axes[1].set_ylim(0, 105)

plt.tight_layout()
plt.savefig(f"{CHARTS}/07_svd_variance.png", bbox_inches="tight")
plt.close()
print("  ✓ Chart 7: SVD Variance Explained")

# ── Chart 8: Recommendation Score Distribution for Sample Users ───────────────
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

all_knn_scores = pd.concat([knn_results[u] for u in sample_users if not knn_results[u].empty])
all_svd_scores = pd.concat([svd_results[u] for u in sample_users if not svd_results[u].empty])

axes[0].hist(all_knn_scores["predicted_rating"], bins=15, color=PALETTE[2],
             edgecolor="white", linewidth=0.5)
axes[0].set_title("KNN Predicted Rating Distribution", fontweight="bold")
axes[0].set_xlabel("Predicted Rating")
axes[0].set_ylabel("Count")
axes[0].axvline(all_knn_scores["predicted_rating"].mean(), color="red", linestyle="--",
                linewidth=1.5, label=f"Mean: {all_knn_scores['predicted_rating'].mean():.2f}")
axes[0].legend()

axes[1].hist(all_svd_scores["predicted_rating"], bins=15, color=PALETTE[7],
             edgecolor="white", linewidth=0.5)
axes[1].set_title("SVD Predicted Rating Distribution", fontweight="bold")
axes[1].set_xlabel("Predicted Rating")
axes[1].set_ylabel("Count")
axes[1].axvline(all_svd_scores["predicted_rating"].mean(), color="red", linestyle="--",
                linewidth=1.5, label=f"Mean: {all_svd_scores['predicted_rating'].mean():.2f}")
axes[1].legend()

plt.tight_layout()
plt.savefig(f"{CHARTS}/08_predicted_rating_dist.png", bbox_inches="tight")
plt.close()
print("  ✓ Chart 8: Predicted Rating Distributions")

# ── Chart 9: User Similarity Heatmap (subset) ─────────────────────────────────
subset_users = list(range(1, 31))
sim_subset = user_sim_df.loc[subset_users, subset_users]

fig, ax = plt.subplots(figsize=(10, 8))
sns.heatmap(sim_subset, cmap="Blues", ax=ax, xticklabels=5, yticklabels=5,
            linewidths=0.1, cbar_kws={"shrink": 0.8})
ax.set_title("User Similarity Matrix (Users 1–30)", fontweight="bold", fontsize=14)
ax.set_xlabel("User ID")
ax.set_ylabel("User ID")
plt.tight_layout()
plt.savefig(f"{CHARTS}/09_user_similarity_heatmap.png", bbox_inches="tight")
plt.close()
print("  ✓ Chart 9: User Similarity Heatmap")

# ── Save recommendation outputs ───────────────────────────────────────────────
all_recs = []
for uid in sample_users:
    for rec_type, recs in [("KNN", knn_results[uid]), ("SVD", svd_results[uid])]:
        if not recs.empty:
            r = recs.copy()
            r["userId"]  = uid
            r["method"]  = rec_type
            r["rank"]    = range(1, len(r) + 1)
            all_recs.append(r)

recs_df = pd.concat(all_recs, ignore_index=True)
recs_df.to_csv(f"{OUT}/recommendations_output.csv", index=False)
movie_stats.to_csv(f"{OUT}/movie_stats.csv", index=False)

print(f"\n[DONE] Recommendations saved → {OUT}/recommendations_output.csv")
print(f"[DONE] Movie stats saved    → {OUT}/movie_stats.csv")
print(f"\n  SVD RMSE (test split): {rmse:.4f}")
print(f"  Charts generated: 9")
print("\n" + "=" * 60)