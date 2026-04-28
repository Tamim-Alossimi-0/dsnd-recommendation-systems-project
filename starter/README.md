# Recommendation Systems with IBM

## Project Summary

Built four recommendation engines for the IBM Watson Studio community platform. The dataset contains 45,993 interactions between 5,149 users and 714 articles, with no explicit ratings — only binary interaction data.

## Files

- `Recommendations_with_IBM.ipynb` — main notebook with EDA, rank-based recs, collaborative filtering, content-based recs, and SVD matrix factorization
- `project_tests.py` — automated test functions to validate solutions
- `top_5.p`, `top_10.p`, `top_20.p` — pickle files for rank-based test validation
- `data/user-item-interactions.csv` — user-article interaction dataset (45,993 rows, 4 columns)

## Methods Overview

| Method | Approach | Best For |
|---|---|---|
| Rank-Based | Sort articles by total interaction count | New users (cold start) |
| Collaborative Filtering | Dot product similarity on binary user-item matrix (5149 x 714), recommend unseen articles from similar users | Users with interaction history |
| Content-Based | TF-IDF on titles → TruncatedSVD (50 dims) → KMeans (50 clusters), rank by popularity within cluster | Any user, article-to-article similarity |
| Matrix Factorization | TruncatedSVD on user-item matrix, cosine similarity on article latent vectors (200 features) | Users with history, latent pattern discovery |

## Key Results

| Metric | Value |
|---|---|
| Total interactions | 45,993 |
| Unique users | 5,149 |
| Unique articles | 714 |
| Median articles per user | 3 |
| Max articles by one user | 364 |
| Most viewed article (id 1429) | 937 views |

## Dependencies

```
scikit-learn
numpy
pandas
matplotlib
```

Install via: `pip install scikit-learn numpy pandas matplotlib`
