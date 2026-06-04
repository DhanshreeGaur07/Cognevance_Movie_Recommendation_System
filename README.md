# 🎬 Movie Recommendation System

A machine learning-powered movie recommendation system that delivers personalized movie suggestions using collaborative filtering techniques. This project implements both **User-Based K-Nearest Neighbors (KNN)** and **Singular Value Decomposition (SVD)** matrix factorization to analyze user preferences and generate accurate recommendations.

---

## 📖 Overview

Recommendation systems are a core component of modern streaming platforms such as Netflix, Amazon Prime Video, and Disney+. This project demonstrates how collaborative filtering can be used to predict user preferences and recommend movies based on historical rating patterns.

The system evaluates multiple recommendation approaches, visualizes dataset characteristics, and generates personalized movie recommendations for users.

---

## ✨ Key Features

### Recommendation Algorithms

* **User-Based Collaborative Filtering**

  * Cosine similarity metric
  * K-Nearest Neighbors (K = 20)
  * Personalized recommendations based on similar users

* **SVD Matrix Factorization**

  * 20 latent factors
  * Implemented using Scikit-learn's `TruncatedSVD`
  * Learns hidden relationships between users and movies

### Data Analysis & Visualization

* Genre distribution analysis
* Movie popularity analysis
* Rating distribution visualization
* User activity analysis
* User similarity heatmaps
* Recommendation insights and performance metrics
* Total of **9 generated visualizations**

### Evaluation

* 80/20 train-test split
* RMSE (Root Mean Squared Error) performance measurement
* Model comparison and validation

### Outputs

* Personalized Top-10 movie recommendations
* Dataset statistics
* Performance metrics
* Visual reports and charts

---

## 📊 Dataset

This project uses a MovieLens-style synthetic dataset designed to simulate real-world user-movie interactions.

| Attribute       | Value       |
| --------------- | ----------- |
| Movies          | 81          |
| Users           | 500         |
| Ratings         | 25,349      |
| Rating Scale    | 0.5 – 5.0   |
| Genres          | 17          |
| Release Years   | 1972 – 2019 |
| Matrix Sparsity | 37.4%       |

---

## 🛠️ Technology Stack

* Python 3.x
* Pandas
* NumPy
* Scikit-learn
* Matplotlib
* Seaborn

---

## 🚀 Installation

### 1. Clone the Repository

```bash
git clone https://github.com/your-username/movie_recommender.git
cd movie_recommender
```

### 2. Install Dependencies

```bash
pip install pandas numpy scikit-learn matplotlib seaborn
```

---

## ▶️ Usage

### Generate the Dataset

```bash
python src/generate_dataset.py
```

This creates:

```text
data/
├── movies.csv
└── ratings.csv
```

### Run the Recommendation Pipeline

```bash
python src/recommendation_system.py
```

The script will:

* Load and preprocess the dataset
* Train KNN and SVD recommendation models
* Evaluate model performance
* Generate visualizations
* Export recommendation results

---

## 📈 Results

### Model Performance

| Metric                   | Value |
| ------------------------ | ----- |
| SVD Test RMSE            | 2.21  |
| Variance Explained       | 62.6% |
| Visualizations Generated | 9     |
| Sample Users Evaluated   | 5     |

### Generated Outputs

* Personalized recommendation lists
* Dataset statistics
* Performance reports
* Visualization charts

---

## 📂 Project Structure

```text
movie_recommender/
│
├── data/
│   ├── movies.csv
│   └── ratings.csv
│
├── src/
│   ├── generate_dataset.py
│   └── recommendation_system.py
│
├── outputs/
│   ├── recommendations_output.csv
│   ├── movie_stats.csv
│   ├── project_report.docx
│   └── charts/
│       ├── chart_1.png
│       ├── chart_2.png
│       ├── ...
│       └── chart_9.png
│
└── README.md
```

---

## 🧠 Recommendation Algorithms

### 1. User-Based KNN Collaborative Filtering

The KNN recommender identifies users with similar rating behavior and leverages their preferences to generate recommendations.

#### Process

1. Construct a user-item rating matrix.
2. Compute cosine similarity between users.
3. Identify the top 20 most similar users.
4. Predict ratings using weighted neighbor preferences.
5. Recommend the highest-scoring unseen movies.

#### Formula

```text
Predicted Rating =
Σ(similarity × neighbor_rating)
--------------------------------
Σ(similarity)
```

---

### 2. SVD Matrix Factorization

SVD reduces the sparse user-item matrix into a lower-dimensional latent space, capturing hidden patterns in user preferences and movie characteristics.

#### Process

1. Build the user-item rating matrix.
2. Apply Truncated SVD with 20 latent factors.
3. Decompose:

```text
R ≈ U × Σ × Vᵀ
```

4. Reconstruct the rating matrix.
5. Predict ratings for unseen movies.
6. Generate Top-N recommendations.

#### Advantages

* Handles sparse datasets effectively
* Captures latent user preferences
* Scales well for larger recommendation systems

---

## 📊 Visualizations

The project automatically generates several analytical visualizations, including:

* Genre distribution
* Movie popularity rankings
* Rating distribution
* User activity distribution
* Average movie ratings
* User similarity heatmap
* Recommendation score analysis
* Model performance metrics
* Dataset statistics overview

---

## 🎯 Sample Output

```text
Top 10 Recommendations for User 101

1. The Dark Knight
2. Inception
3. Interstellar
4. The Matrix
5. Gladiator
6. Fight Club
7. The Prestige
8. Whiplash
9. Shutter Island
10. Parasite
```

---

## 🔮 Future Improvements

* Item-based collaborative filtering
* Hybrid recommendation models
* Deep learning-based recommenders
* Real MovieLens dataset integration
* Web application dashboard
* Real-time recommendation API
* Content-based filtering using movie metadata

---

## 📚 Learning Outcomes

This project demonstrates:

* Collaborative filtering techniques
* Similarity-based recommendation systems
* Matrix factorization methods
* Model evaluation using RMSE
* Exploratory data analysis (EDA)
* Data visualization and reporting
* End-to-end machine learning workflow

---

## 📄 License

This project is available under the MIT License. Feel free to use, modify, and distribute it for educational and research purposes.

---

## 👨‍💻 Author

Developed as a machine learning and recommender systems project to explore collaborative filtering techniques and personalized recommendation engines.
