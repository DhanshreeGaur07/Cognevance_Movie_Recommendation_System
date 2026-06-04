"""
Generate a realistic synthetic MovieLens-style dataset for the Movie Recommendation System.
Structure mirrors the actual MovieLens 100K dataset.
"""
import pandas as pd
import numpy as np
import os

np.random.seed(42)

# ── Movie catalog ──────────────────────────────────────────────────────────────
GENRES = ["Action","Adventure","Animation","Children","Comedy","Crime","Documentary","Drama","Fantasy","Horror","Musical","Mystery",
"Romance","Sci-Fi","Thriller","War","Western"]

MOVIES_RAW = [
    (1,"Toy Story (1995)","Animation|Children|Comedy"),
    (2,"Jumanji (1995)","Adventure|Children|Fantasy"),
    (3,"Grumpier Old Men (1995)","Comedy|Romance"),
    (4,"Waiting to Exhale (1995)","Comedy|Drama|Romance"),
    (5,"Father of the Bride Part II (1995)","Comedy"),
    (6,"Heat (1995)","Action|Crime|Thriller"),
    (7,"Sabrina (1995)","Comedy|Romance"),
    (8,"Tom and Huck (1995)","Adventure|Children"),
    (9,"Sudden Death (1995)","Action"),
    (10,"GoldenEye (1995)","Action|Adventure|Thriller"),
    (11,"American President, The (1995)","Comedy|Drama|Romance"),
    (12,"Dracula: Dead and Loving It (1995)","Comedy|Horror"),
    (13,"Balto (1995)","Adventure|Animation|Children"),
    (14,"Nixon (1995)","Drama"),
    (15,"Cutthroat Island (1995)","Action|Adventure|Romance"),
    (16,"Casino (1995)","Crime|Drama"),
    (17,"Sense and Sensibility (1995)","Drama|Romance"),
    (18,"Four Rooms (1995)","Comedy|Mystery|Thriller"),
    (19,"Ace Ventura: When Nature Calls (1995)","Comedy"),
    (20,"Money Train (1995)","Action|Comedy|Crime|Drama|Thriller"),
    (21,"Get Shorty (1995)","Comedy|Crime|Thriller"),
    (22,"Copycat (1995)","Crime|Drama|Horror|Mystery|Thriller"),
    (23,"Assassins (1995)","Action|Crime|Thriller"),
    (24,"Powder (1995)","Drama|Sci-Fi"),
    (25,"Leaving Las Vegas (1995)","Drama|Romance"),
    (26,"Othello (1995)","Drama"),
    (27,"Now and Then (1995)","Children|Drama"),
    (28,"Persuasion (1995)","Drama|Romance"),
    (29,"City of Lost Children, The (La Cité des enfants perdus) (1995)","Adventure|Drama|Fantasy|Mystery|Sci-Fi"),
    (30,"Shanghai Triad (Yao a yao yao dao waipo qiao) (1995)","Crime|Drama"),
    (31,"Dangerous Minds (1995)","Drama"),
    (32,"12 Monkeys (Twelve Monkeys) (1995)","Mystery|Sci-Fi|Thriller"),
    (33,"Wings of Courage (1995)","Adventure|Romance"),
    (34,"Babe (1995)","Children|Drama"),
    (35,"Carrington (1995)","Drama|Romance"),
    (36,"Dead Man (1995)","Comedy|Drama|Western"),
    (37,"Across the Sea of Time (1995)","Children|Documentary"),
    (38,"It Takes Two (1995)","Children|Comedy"),
    (39,"Clueless (1995)","Comedy|Romance"),
    (40,"Dumb & Dumber (Dumb and Dumber) (1994)","Comedy"),
    (41,"Sleepers (1996)","Thriller"),
    (42,"Bed of Roses (1996)","Drama|Romance"),
    (43,"Beautiful Girls (1996)","Drama|Romance"),
    (44,"Brothers McMullen, The (1995)","Comedy|Drama|Romance"),
    (45,"Home for the Holidays (1995)","Comedy|Drama"),
    (46,"Mr. Holland's Opus (1995)","Drama|Musical"),
    (47,"Seven (a.k.a. Se7en) (1995)","Mystery|Thriller"),
    (48,"Swimming with Sharks (1994)","Comedy|Crime|Drama|Thriller"),
    (49,"Ghost in the Shell (Kôkaku kidôtai) (1995)","Animation|Sci-Fi"),
    (50,"Usual Suspects, The (1995)","Crime|Mystery|Thriller"),
    (51,"Guardian Angel (1994)","Action|Drama|Thriller"),
    (52,"Mighty Aphrodite (1995)","Comedy|Drama|Romance"),
    (53,"Lamerica (1994)","Adventure|Drama"),
    (54,"Big Green, The (1995)","Children|Comedy"),
    (55,"Georgia (1995)","Drama|Musical"),
    (56,"Kids of the Round Table (1995)","Adventure|Children|Comedy|Fantasy"),
    (57,"Home Alone 3 (1997)","Children|Comedy"),
    (58,"Postman, The (Postino, Il) (1994)","Drama|Romance"),
    (59,"Three Colors: Red (Trois couleurs: Rouge) (1994)","Drama|Mystery|Romance"),
    (60,"Three Colors: Blue (Trois couleurs: Bleu) (1993)","Drama|Musical"),
    (100,"Fargo (1996)","Comedy|Crime|Drama|Thriller"),
    (101,"Pulp Fiction (1994)","Comedy|Crime|Drama|Thriller"),
    (102,"Schindler's List (1993)","Drama|War"),
    (103,"Forrest Gump (1994)","Comedy|Drama|Romance|War"),
    (104,"Silence of the Lambs, The (1991)","Crime|Horror|Thriller"),
    (105,"The Shawshank Redemption (1994)","Crime|Drama"),
    (106,"The Dark Knight (2008)","Action|Crime|Drama|Thriller"),
    (107,"Inception (2010)","Action|Crime|Drama|Mystery|Sci-Fi|Thriller"),
    (108,"The Matrix (1999)","Action|Sci-Fi|Thriller"),
    (109,"Goodfellas (1990)","Crime|Drama"),
    (110,"The Godfather (1972)","Crime|Drama"),
    (111,"Star Wars: Episode IV (1977)","Action|Adventure|Sci-Fi"),
    (112,"Interstellar (2014)","Sci-Fi|Drama"),
    (113,"The Lord of the Rings: The Fellowship of the Ring (2001)","Adventure|Fantasy"),
    (114,"Avengers: Endgame (2019)","Action|Adventure|Sci-Fi"),
    (115,"Get Out (2017)","Horror|Mystery|Thriller"),
    (116,"La La Land (2016)","Drama|Musical|Romance"),
    (117,"Mad Max: Fury Road (2015)","Action|Adventure|Sci-Fi|Thriller"),
    (118,"Parasite (2019)","Comedy|Drama|Thriller"),
    (119,"Whiplash (2014)","Drama|Musical"),
    (120,"Gone Girl (2014)","Drama|Mystery|Thriller"),
]

movies_df = pd.DataFrame(MOVIES_RAW, columns=["movieId","title","genres"])

# ── Simulate user ratings ──────────────────────────────────────────────────────
N_USERS = 500
N_RATINGS = 20000

# Each user rates between 20-150 movies
user_ids = np.arange(1, N_USERS + 1)
movie_ids = movies_df["movieId"].values

# Create genre-based user taste profiles (users prefer certain genres)
user_genre_pref = np.random.dirichlet(np.ones(len(GENRES)) * 0.5, size=N_USERS)

def genre_vector(genre_str):
    v = np.zeros(len(GENRES))
    for g in genre_str.split("|"):
        if g in GENRES:
            v[GENRES.index(g)] = 1
    norm = v.sum()
    return v / norm if norm > 0 else v

movie_genre_vecs = np.stack([genre_vector(row["genres"]) for _, row in movies_df.iterrows()])

# Generate ratings with taste affinity
rows = []
timestamps_base = 830000000
for uid in user_ids:
    n_rate = np.random.randint(20, min(150, len(movie_ids)))
    # affinity score for each movie
    affinity = movie_genre_vecs @ user_genre_pref[uid - 1]
    probs = affinity / affinity.sum()
    chosen = np.random.choice(len(movie_ids), size=n_rate, replace=False, p=probs)
    for mid_idx in chosen:
        mid = movie_ids[mid_idx]
        base = 2.5 + 2.5 * (affinity[mid_idx] / affinity.max())
        rating = np.clip(np.random.normal(base, 0.5), 0.5, 5.0)
        rating = round(rating * 2) / 2  # MovieLens uses 0.5 steps
        ts = timestamps_base + np.random.randint(0, 60_000_000)
        rows.append((uid, mid, rating, ts))

ratings_df = pd.DataFrame(rows, columns=["userId","movieId","rating","timestamp"])
ratings_df = ratings_df.sample(frac=1, random_state=42).reset_index(drop=True)

# Save datasets
out = "/home/claude/movie_recommender/data"
os.makedirs(out, exist_ok=True)
movies_df.to_csv(f"{out}/movies.csv", index=False)
ratings_df.to_csv(f"{out}/ratings.csv", index=False)

print(f"Movies: {len(movies_df)}")
print(f"Ratings: {len(ratings_df)}")
print(f"Users: {ratings_df['userId'].nunique()}")
print(ratings_df.describe())