# Goodreads Book Recommendation System (Two-Tower Neural Network + FAISS + ONNX)

An end-to-end, production-ready neural recommendation and semantic search engine built on the **Goodreads `goodbooks-10k`** dataset (10,000 books, 5.97M raw interactions, 200,000 sampled training/eval interactions, 50,104 mapped users).

It combines a **Keras Two-Tower Deep Learning architecture**, **FAISS (`IndexFlatIP`)** vector retrieval, and a **lightweight ONNX Runtime + NumPy production serving layer** (~129 MB RAM RSS) ready for free-tier cloud deployment on Render.

---

## Core Capabilities

1. **Semantic Concept Search (`POST /api/search`)**: Natural-language book discovery (e.g., *"gritty cyberpunk detective"*, *"magic school and wizards"*) encoded via `all-MiniLM-L6-v2` (384-d) with optional genre filtering and FAISS cosine retrieval.
2. **Personalized Recommendations (`POST /api/recommend/personalized`)**: Maps a User ID through the **User Tower** to a 64-d taste vector and retrieves nearest catalog books via FAISS, including `<UNKNOWN>` cold-start user fallback.
3. **Item-to-Item Similarity (`POST /api/recommend/similar`)**: Computes book-to-book similarity in the shared 64-d **Book Tower** latent space with live title/author autocomplete (`GET /api/books`).

---

## Verified Benchmarks & Production Footprint

| Metric | Value | Notes |
| :--- | :--- | :--- |
| **Catalog Size** | `10,000` books (`16` genres) | From `goodbooks-10k` metadata + tag resolution |
| **User Vocabulary** | `50,104` mapped users | Plus `<UNKNOWN>` & `<MISSING>` tokens |
| **Offline Hit Rate @ 10** | **`26.80%`** | 500 test interactions vs. 50 negative samples each (random baseline: 19.61%) |
| **Mean Reciprocal Rank (MRR)** | **`0.1276`** | Evaluated on held-out test split via `src/evaluate.py` |
| **Test Set Accuracy (BCE)** | `69.04%` (`loss: 0.6041`) | 160k train / 20k val / 20k test split |
| **Serving RAM Footprint** | **`128.6 MB` RSS** | Pure-NumPy User Tower + ONNX MiniLM + FAISS (no TF/PyTorch in prod image) |
| **Two-Tower Retrieval Latency** | **`~2–10 ms`** | Measured end-to-end inside FastAPI |
| **Artifact Bundle Size** | **`18.7 MB`** | Self-contained `artifacts/` ready for Render / Docker |

---

## Tech Stack

| Layer | Technologies |
| :--- | :--- |
| **Deep Learning (Training)** | `TensorFlow` / `Keras` (Two-Tower Functional API), `Sentence-Transformers` (`all-MiniLM-L6-v2`) |
| **Inference Optimization** | `ONNX Runtime` (bit-accurate MiniLM, `cos_sim = 1.0`), Pure-`NumPy` User Tower (`max_diff = 4.3e-4`) |
| **Vector Search** | `FAISS` (`IndexFlatIP` over L2-normalized 64-d and 384-d embeddings) |
| **Web API & UI** | `FastAPI`, `Uvicorn`, `Pydantic`, `Jinja2`, Responsive Glassmorphism HTML/JS Dashboard |
| **Data Engineering** | `Pandas`, `PyArrow` (Parquet), `NumPy`, `scikit-learn` |
| **Testing & DevOps** | `Pytest`, `HTTPX`, `Docker`, `Docker Compose`, `Render Blueprint`, `GitHub Actions` |

---

## Architecture

```text
                   [ User Tower ]                           [ Book Tower ]
                         |                                        |
                  ( mapped_user_id )                       ( mapped_book_id )
                         |                                 ( mapped_author_id )
                         |                                 ( mapped_genre_id )
                         |                                 ( 384-d Title vector )
                         v                                        v
            [ 64-d User Embedding ]                  [ 64-d Book Embedding ]
                         \                                      /
                          \---> [ Normalized Dot Product ] <---/
                                            |
                                            v
                              [ Sigmoid Classification ]

Production Serving (`src/api/`):
  * User Tower  -> Exported to compact `user_tower_weights.npz` (pure NumPy forward pass)
  * Query Text  -> ONNX Runtime `all-MiniLM-L6-v2` -> 384-d FAISS IndexFlatIP
  * Book Space  -> Pre-indexed 64-d Book Tower vectors -> FAISS `books.index`
```

---

## Project Structure

```text
goodreads-recommendation-system/
├── .github/workflows/test.yml       # CI pipeline (Python 3.11 + pytest)
├── artifacts/                       # Self-contained production serving assets (~18.7 MB)
│   ├── mappings/                    # user_mapping.json & book_mapping.json
│   ├── books_catalog.parquet        # 10,000 cleaned book metadata rows
│   ├── book_embeddings.npy          # 64-d Book Tower embeddings
│   ├── books.index                  # 64-d FAISS IndexFlatIP
│   ├── title_vectors.npz            # Float16 compressed 384-d title vectors
│   ├── user_tower_weights.npz       # Pure-NumPy User Tower weights
│   ├── sample_users.json            # Verified active user profiles
│   └── model_metrics.json           # Evaluation & catalog telemetry
├── results/                         # Evaluation report & embedding plots
├── src/
│   ├── api/
│   │   ├── app.py                   # FastAPI application, CORS, lifespan & endpoints
│   │   ├── search.py                # FAISS IndexFlatIP wrapper
│   │   ├── semantic.py              # ONNX Runtime MiniLM encoder
│   │   ├── user_tower.py            # Pure-NumPy User Tower inference module
│   │   └── templates/index.html     # Interactive dashboard UI
│   ├── data/
│   │   ├── ingest.py                # Download goodbooks-10k raw CSVs
│   │   └── preprocess.py            # Genre resolution, splitting, ID mappings
│   ├── models/
│   │   ├── encoder.py               # SentenceTransformer title vectorization
│   │   ├── train.py                 # Keras Two-Tower training pipeline
│   │   ├── generate_embeddings.py   # Book Tower catalog embedding extraction
│   │   └── export_serving.py        # Export compact artifacts/ & verify parity
│   └── evaluate.py                  # Offline Hit Rate @ 10 & MRR evaluation
├── tests/                           # Pytest suite (data, model, NumPy parity, API)
├── Dockerfile                       # Production container (python:3.11-slim + ONNX)
├── docker-compose.yml               # Local Docker Compose runner
├── render.yaml                      # One-click Render Blueprint deployment
├── requirements.txt                 # Full training + testing + serving dependencies
├── requirements-deploy.txt          # Slim production serving dependencies
├── DEPLOYMENT.md                    # Step-by-step Render & Vercel deployment guide
└── README.md
```

---

## Quick Start (Run Live Server Immediately)

Because production `artifacts/` are included in the repository, you can boot the API and dashboard right away without retraining:

```bash
pip install -r requirements-deploy.txt
uvicorn src.api.app:app --host 0.0.0.0 --port 8000
```

Open:
- **Interactive Dashboard**: `http://localhost:8000`
- **Swagger API Docs**: `http://localhost:8000/docs`
- **Health Check**: `http://localhost:8000/health`

### API Endpoints
- `GET /health` — Service health, catalog/user counts, active runtime backend, uptime
- `GET /api/stats` — Model metrics, genres, and runtime info
- `GET /api/samples` — Verified active user profiles and featured books
- `GET /api/books?q=...&genre=...` — Fast catalog autocomplete search
- `POST /api/search` — Semantic search (`{"query": "magic school", "top_k": 12, "genre": "Fantasy"}`)
- `POST /api/recommend/similar` — Item-to-item FAISS search (`{"book_id": 2, "top_k": 12}`)
- `POST /api/recommend/personalized` — Personalized User Tower search (`{"user_id": 51105, "top_k": 12}`)

---

## Re-Running the Full Training Pipeline

```bash
pip install -r requirements.txt
python -m src.data.ingest
python -m src.data.preprocess
python -m src.models.encoder
python -m src.models.train
python -m src.models.generate_embeddings
python -m src.evaluate
python -m src.models.export_serving
```

## Running Tests

```bash
pytest tests/ -v
```

## Cloud Deployment (Render / Docker)

See [DEPLOYMENT.md](DEPLOYMENT.md) for 1-click **Render** deployment (`render.yaml` + `Dockerfile`), Docker Compose usage, and optional **Vercel** frontend integration.
