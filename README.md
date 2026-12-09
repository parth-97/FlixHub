# FlixHub

Content-based movie and TV show recommendations: your TF-IDF + cosine similarity notebook, rebuilt as a FastAPI service with a web frontend.

## Features
- Title search with suggestions while typing (case, accent and punctuation insensitive, typo tolerant)
- Separate movie and TV show recommendations, with similarity scores
- Adjustable result count (per section) and minimum similarity
- Duplicate-title handling ("Same title, different release")
- "Recently added" shelf from the dataset's `date_added` (**not** a popularity chart; the dataset has no popularity data)
- Optional TMDB posters; everything else works without them
- Responsive dark UI, loading, empty and error states, shareable `?id=` links

## Technologies
Python, FastAPI, Pydantic, NumPy, SciPy, pandas, scikit-learn (training), HTTPX, HTML/CSS/JavaScript, pytest, Docker.

## Machine learning methodology
1. **Cleaning** (`clean_dataset`): fill missing text, drop untitled rows and duplicates (same normalised title, type, year, director and description), and move durations misplaced in `rating`.
2. **Features** (`TextCleaner`): genres, director, cast (first 10), country, rating, type and description. Director and genres count twice.
3. **Vectorising**: TF-IDF with sublinear term frequency, 32-bit sparse matrix.
4. **Meaning (optional, recommended)**: a sentence-embedding model (`all-MiniLM-L6-v2`) turns each title's type, genres and description into a 384-number vector, stored as `embeddings.npy` (about 7 MB). This links titles that describe the same idea in different words (for example, "deadly children's games" and "sadistic games to survive"), which TF-IDF cannot.
5. **Similarity**: final score = `(1 - w) × TF-IDF cosine + w × embedding cosine`, with `w` = `SEMANTIC_WEIGHT` (default 0.6; 0 = TF-IDF only). Without `embeddings.npy` the app uses TF-IDF only. Serving needs no PyTorch; only training does. TF-IDF rows are L2-normalised, so one sparse matrix-vector product gives the cosine similarity of the selected title to every other. No N×N matrix.

### Changes from the notebook (`notebooks/`, kept unmodified)
| Notebook | FlixHub |
|---|---|
| Dense 8807×8807 matrix (about 620 MB as float64) | One row computed per request; matrix file about 1.4 MB |
| `re.search`: partial, case-sensitive, breaks on `(` `*` `?` | Whole-title match on normalised text, with suggestions |
| Self removed by skipping the first sorted row | Selected title excluded by row index |
| Names split into words (every "David" matched) | One token per person or genre |
| Field values share one vocabulary | Field prefixes (`cast_`, `genre_`, ...) |
| Description not de-stopworded | Common English words removed |
| `np.save` on a sparse matrix | `scipy.sparse.save_npz` |
| Result count shared between movies and TV | Count applies to each |
| Default threshold 0.5 | Default 0.01 (scores above 0.5 are rare) |

**Scores and rankings differ from the notebook.** `Chappie` still returns `District 9` first.

**Titles are not features.** Adding them made unrelated titles match on a shared word (`Blood & Water` → `Lady in the Water`).

**Quality caveat:** there are no user ratings, so recommendation accuracy has not been measured. The settings were chosen by inspecting examples and a genre-overlap check, which is partly circular because genre is an input.

## Dataset
Netflix titles CSV: 8,807 rows, 12 columns (`show_id, type, title, director, cast, country, date_added, release_year, rating, duration, listed_in, description`); 8,803 remain after cleaning. It is a static snapshot with releases up to 2021. It is commonly distributed as "Netflix Movies and TV Shows" on Kaggle; check its licence before publishing.

The shipped `artifacts/` were built from a [public copy](https://github.com/matthew2004-ap/Netflix_Projects) whose row count, missing-value counts and sample recommendations match the notebook's saved outputs. Retrain with your own file to be certain.

## Architecture
```mermaid
flowchart LR
  CSV[netflix_data.csv] --> T[scripts/train_model.py] --> A[(artifacts)]
  B[Browser: frontend/] -->|REST| R[api/routes.py]
  R --> S[RecommendationService] --> A
  R --> M[TmdbService] -.optional.-> TMDB[(TMDB API)]
```
```
app/        main.py, config.py, api/, services/, models/, utils/
artifacts/  movie_data.csv, tfidf_matrix.npz, tfidf_vectorizer.pkl, embeddings.npy (after training), manifest.json
frontend/   index.html, style.css, script.js, config.js, vercel.json
scripts/    train_model.py
tests/      test_recommendations.py
```

## Install and run
Needs Python 3.12 or 3.13.
```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
cp .env.example .env               # Windows: copy .env.example .env
uvicorn app.main:app --reload
```
Open http://127.0.0.1:8000 (app) or http://127.0.0.1:8000/docs (Swagger UI).

Docker: `docker build -t flixhub . && docker run -p 8000:8000 flixhub`

## Train the model
Only needed when the data or features change; the server never trains.
```bash
# put your file at data/netflix_data.csv
pip install -r requirements-train.txt      # large: installs PyTorch
python -m scripts.train_model               # downloads the model once; a few minutes on CPU
# TF-IDF only, no PyTorch:  python -m scripts.train_model --no-embeddings
pytest
python -m scripts.check_pairs               # do titles you expect to match rank well?
```
`scripts/expected_pairs.txt` lists pairs such as `Squid Game | Alice in Borderland`; edit it, and compare weights to choose `SEMANTIC_WEIGHT`.
Commit the new `artifacts/`. The server checks file checksums and row counts and refuses to start on a mismatch. It does not load the pickle (kept for reuse); never unpickle files from untrusted sources.

## Environment variables
| Name | Default | Purpose |
|---|---|---|
| `TMDB_API_KEY` | empty | v3 key or v4 read token; enables posters |
| `CORS_ORIGINS` | empty | Comma-separated frontend origins, if hosted separately |
| `RATE_LIMIT_PER_MINUTE` | 120 | Per IP, per process; 0 disables |
| `TRUSTED_PROXY_HOPS` | 0 | Which `X-Forwarded-For` entry (from the right) is the client |
| `LOG_LEVEL` | INFO | |
| `SEMANTIC_WEIGHT` | 0.6 | Share of the score from embeddings (needs `embeddings.npy`) |
| `DEFAULT_LIMIT`, `DEFAULT_MIN_SCORE` | 10, 0.01 | API defaults |
| `SERVE_FRONTEND` | true | Serve `frontend/` from FastAPI |
| `ARTIFACTS_DIR`, `FRONTEND_DIR`, `TMDB_TIMEOUT` | project folders, 4 | Overrides |

**TMDB:** create an account at themoviedb.org, request an API key under Settings → API, and put it in `.env` or your host's environment settings. Keep the attribution shown in the footer and check TMDB's terms for your use. Posters are shown only when title and year match.

## API
| Endpoint | Parameters | Returns |
|---|---|---|
| `GET /api/health` | | status, title count, TMDB flag |
| `GET /api/search` | `q`, `limit` (1–25) | matching titles |
| `GET /api/recommendations` | `title` or `id`, `limit` (1–50), `min_score` (0–1) | `query`, `other_matches`, `movies`, `tv_shows` |
| `GET /api/movie/{title}` | | details and other same-title entries |
| `GET /api/recent` | `limit` (1–30) | latest additions |
| `GET /api/posters` | `ids` (comma separated) | poster URLs |

Errors: 404 (unknown title, with `suggestions`), 422 (invalid input), 429 (rate limit), 503 (model not loaded).

## Deployment
### 1. GitHub
Create an empty repository on GitHub, then from the project folder:
```bash
git init -b main
git add .
git status        # confirm .env and data/*.csv are NOT listed
git commit -m "FlixHub"
git remote add origin https://github.com/<you>/FlixHub.git
git push -u origin main
```

### 2. Render (backend and frontend together, simplest)
1. Render dashboard → **New → Blueprint** → select the repository (`render.yaml` is detected).
2. Enter `TMDB_API_KEY` (or leave blank). Leave `CORS_ORIGINS` blank.
3. Deploy, then open the `onrender.com` URL.

Free services sleep after 15 minutes without traffic and take about a minute to wake ([Render docs](https://render.com/docs/free)).

**Check the rate limiter's client IP:** set `LOG_LEVEL=DEBUG`, make a request, and find your public IP in the `X-Forwarded-For` log line. Set `TRUSTED_PROXY_HOPS` to its position counted from the right (1 = last), then restore `INFO`. The value 3 comes from an unconfirmed [community report](https://community.render.com/t/what-number-of-proxies-sit-in-front-of-an-express-app-deployed-on-render/35981).

### 3. Optional: frontend on Vercel
1. In `frontend/config.js` set `window.FLIXHUB_API_BASE = "https://<your-service>.onrender.com";` and push.
2. Vercel → **Add New → Project** → import the repo, set **Root Directory** to `frontend`, framework "Other", no build command.
3. On Render set `CORS_ORIGINS=https://<your-project>.vercel.app` (exact origin, no trailing slash) and redeploy.

### 4. Test the live app
```bash
BASE=https://<your-service>.onrender.com
curl $BASE/api/health
curl "$BASE/api/recommendations?title=chappie&limit=5"
curl -i "$BASE/api/recommendations?title=zzzz"     # expect 404
```
Then in the browser: search with suggestions, change the result count, open a card, try a misspelling, and check on a phone. If you use Vercel, confirm there are no CORS errors in the browser console.

## Tests
`pytest` covers cleaning, matching, duplicates, missing data, artifact validation, endpoints, invalid input, rate limiting, CORS, and TMDB failure handling (mocked).

## Screenshots
Captured locally without web fonts or TMDB posters.

![Home](docs/screenshots/home.png)
![Suggestions](docs/screenshots/autocomplete.png)
![Recommendations](docs/screenshots/recommendations.png)
![Details](docs/screenshots/details.png)
![Mobile](docs/screenshots/mobile.png)

## Limitations and future improvements
- Content similarity only; no personalisation. Add user feedback and measure quality offline.
- Tune `SEMANTIC_WEIGHT` and try other embedding models using real feedback.
- Refresh the catalogue; it is a static snapshot.
- Shared (Redis) rate limiting and poster cache if running several instances.
- Frontend tests in CI.

FlixHub is not affiliated with Netflix.
