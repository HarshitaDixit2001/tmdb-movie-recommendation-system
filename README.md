# 🎬 TMDB Movie Recommendation System

A content-based movie recommendation system that suggests similar movies using NLP feature engineering and cosine similarity. Built and run entirely in a **Jupyter Notebook** on the **TMDB 5000 Movies Dataset**.

## How It Works

1. **Data Merging** — Combines `tmdb_5000_movies.csv` and `tmdb_5000_credits.csv` on movie title into a single dataframe.
2. **Feature Selection** — Keeps `movie_id`, `title`, `overview`, `genres`, `keywords`, `cast`, and `crew`.
3. **Feature Extraction**
   - Parses stringified JSON columns (`genres`, `keywords`, `cast`, `crew`) using `ast.literal_eval`
   - Extracts genre and keyword names
   - Extracts the top 3 billed cast members
   - Extracts the director's name from the crew list
4. **Feature Fusion** — Merges `overview + genres + keywords + cast + crew` into a single `tags` column representing each movie's content.
5. **Text Preprocessing (NLP)**
   - Lowercasing
   - Tokenization
   - **Stemming** via NLTK's `PorterStemmer` (e.g. *loving → love*, *lovers → lover*)
   - Removing whitespace inside multi-word names/keywords (e.g. *"Science Fiction" → "sciencefiction"*) so they're treated as a single token
6. **Vectorization** — Converts each movie's `tags` into a numeric vector using `CountVectorizer` (Bag-of-Words, top 5000 features, English stopwords removed).
7. **Similarity Computation** — Computes pairwise **cosine similarity** across all 4,809 movies to build a similarity matrix.
8. **Recommendation Function** — Given a movie title, returns the top 5 most similar movies based on cosine similarity score.

## Tech Stack

- **Python**
- **Pandas / NumPy** — data wrangling
- **NLTK** — text preprocessing & stemming
- **Scikit-learn** — `CountVectorizer`, `cosine_similarity`
- **Jupyter Notebook** — development environment

## Dataset

[TMDB 5000 Movie Dataset](https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata) (Kaggle) — 4,809 movies with metadata including cast, crew, genres, and keywords.

## Usage

Run the notebook cells in order. At the end, call:

```python
recommend('Avatar')
```

**Output:**
```
Aliens vs Predator: Requiem
Aliens
Falcon Rising
Independence Day
Titan A.E.
```

The notebook also serializes the processed dataframe and similarity matrix using `pickle` (`movie_dict.pkl`, `similarity.pkl`) for reuse without recomputation.

## Project Structure

```
├── tmdb_5000_movies.csv
├── tmdb_5000_credits.csv
├── movie_recommendation.ipynb
├── movie_dict.pkl
├── similarity.pkl
└── README.md
```

## Key Concepts Demonstrated

- Feature engineering from unstructured/nested data
- NLP text preprocessing pipeline (stemming, tokenization)
- Bag-of-Words vectorization
- Cosine similarity for content-based filtering
- Building a reusable recommendation function

## Future Improvements

- Swap `CountVectorizer` for `TfidfVectorizer` to down-weight common terms
- Add a Streamlit front-end for interactive movie search
- Incorporate movie posters via the TMDB API
- Experiment with weighting cast/director more heavily than overview text
  
👩‍💻 Author
Harshita Dixit

GitHub: HarshitaDixit2001

⭐ Support
If you find this project useful, consider giving the repository a ⭐ on GitHub.
