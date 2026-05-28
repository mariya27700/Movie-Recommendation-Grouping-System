# Movie Recommendation Grouping System

This is a beginner-friendly Unsupervised Machine Learning project built using Python, Pandas, NumPy, Matplotlib, Seaborn, and Scikit-Learn.

The project groups movies into different clusters based on features like rating, watch time, likes, and popularity using the KMeans Clustering algorithm.

---

# Features

* Movie dataset analysis
* Null value handling
* Statistical analysis using NumPy and Pandas
* Data visualization using Matplotlib and Seaborn
* Feature scaling using StandardScaler
* Elbow Method for optimal cluster selection
* Movie grouping using KMeans Clustering
* Cluster visualization
* New movie prediction

---

# Technologies Used

* Python
* Pandas
* NumPy
* Matplotlib
* Seaborn
* Scikit-Learn

---

# Machine Learning Algorithm Used

* KMeans Clustering

---

# Dataset Columns

| Column     | Description               |
| ---------- | ------------------------- |
| movie_id   | Movie ID                  |
| rating     | Movie rating              |
| watch_time | Movie duration in minutes |
| likes      | Number of likes           |
| popularity | Popularity score          |

---

# Project Workflow

1. Load dataset
2. Handle missing values
3. Perform data analysis
4. Visualize data
5. Select features
6. Scale features
7. Apply Elbow Method
8. Train KMeans model
9. Predict clusters
10. Visualize clusters
11. Predict new movie category

---

# Data Visualizations

The project includes:

* Histogram
* Scatter Plot
* Heatmap
* Cluster Visualization

---

# Feature Selection

```python
X = df[["rating","watch_time","likes","popularity"]]
```

---

# Feature Scaling

```python
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
```

---

# Elbow Method

The Elbow Method is used to determine the optimal number of clusters for the KMeans algorithm.

---

# Model Training

```python
model = KMeans(
    n_clusters=3,
    random_state=42
)
```

---

# Example Prediction

```python
new_movie = pd.DataFrame({
    "rating":[9.1],
    "watch_time":[150],
    "likes":[15000],
    "popularity":[98]
})
```

---

# Prediction Categories

* Highly Recommended
* Not Highly Recommended
* Long Binge-Watch Movie

---

# Learning Outcomes

This project helped me learn:

* Unsupervised Machine Learning
* KMeans Clustering
* Data preprocessing
* Feature scaling
* Elbow Method
* Data visualization
* Cluster prediction
* Working with real-world datasets

---

# Future Improvements

* Add more movie features
* Build a GUI or web app
* Use larger datasets
* Add recommendation similarity system
* Try advanced clustering algorithms

---

# Author

Mariya Ann
