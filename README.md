# Recommendation Systems with IBM

Build recommendation engines for articles on the IBM Watson Studio platform using rank-based, collaborative filtering, content-based, and matrix factorization methods. Built as part of the Udacity Data Scientist Nanodegree.

## Getting Started

The main notebook is in `starter/Recommendations_with_IBM.ipynb`. The dataset is in `starter/data/user-item-interactions.csv`.

### Dependencies

```
scikit-learn
numpy
pandas
matplotlib
```

### Installation

1. Install the required packages:

```
pip install scikit-learn numpy pandas matplotlib
```

2. Open the notebook:

```
jupyter notebook starter/Recommendations_with_IBM.ipynb
```

## Project Overview

The dataset contains 45,993 user-article interactions across 5,149 users and 714 articles on the IBM Watson Studio community platform. Four recommendation strategies are implemented:

- **Rank-Based** — recommends the most popular articles by interaction count (cold start solution)
- **User-User Collaborative Filtering** — dot product similarity on a binary user-item matrix to find similar users, then recommends their unseen articles
- **Content-Based** — TF-IDF on article titles + Truncated SVD (LSA) dimensionality reduction + KMeans clustering (50 clusters) to group related articles
- **Matrix Factorization (SVD)** — Truncated SVD decomposition of the user-item matrix, cosine similarity between article latent vectors (200 features) to find similar articles

## Built With

- [scikit-learn](https://scikit-learn.org/) — TF-IDF, KMeans, TruncatedSVD, cosine similarity
- [pandas](https://pandas.pydata.org/) — data loading, user-item matrix construction
- [NumPy](https://numpy.org/) — dot product similarity, matrix operations
- [matplotlib](https://matplotlib.org/) — visualizations and elbow plots

## License

[License](LICENSE.txt)
