from contextlib import asynccontextmanager
import json
import math
import os
import time
from typing import Optional

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from src.api.search import BookSearchIndex
from src.api.user_tower import NumpyUserTower

# Primary production artifacts directory (committed lightweight serving assets)
ARTIFACTS_DIR = os.getenv("ARTIFACTS_DIR", "artifacts")
PROCESSED_DATA_DIR = os.path.join("data", "processed")

TEMPLATES_DIR = os.path.join(os.path.dirname(__file__), "templates")
templates = Jinja2Templates(directory=TEMPLATES_DIR)

# Global dictionary to hold loaded serving assets
assets: dict = {}


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, description="Text query to search for books")
    top_k: int = Field(12, ge=1, le=50)
    genre: Optional[str] = Field(None, description="Optional genre filter")


class SimilarRequest(BaseModel):
    book_id: int = Field(..., description="Goodreads Book ID to find similar books for")
    top_k: int = Field(12, ge=1, le=50)


class RecommendRequest(BaseModel):
    user_id: int = Field(..., description="User ID to get personalized recommendations for")
    top_k: int = Field(12, ge=1, le=50)


def _resolve_asset_dir() -> str:
    """
    Uses compact production artifacts/ when available, falling back to data/processed/.
    """
    if os.path.exists(os.path.join(ARTIFACTS_DIR, "books_catalog.parquet")):
        return ARTIFACTS_DIR
    if os.path.exists(os.path.join(PROCESSED_DATA_DIR, "books_catalog.parquet")):
        return PROCESSED_DATA_DIR
    raise FileNotFoundError(
        "No serving catalog found in 'artifacts/' or 'data/processed/'. "
        "Run the training pipeline and export_serving.py first."
    )


def _load_semantic_encoder():
    """
    Loads the lightweight ONNX MiniLM encoder by default (no PyTorch overhead),
    falling back to SentenceTransformer if onnxruntime is unavailable.
    """
    try:
        from src.api.semantic import ONNXMiniLMEncoder

        encoder = ONNXMiniLMEncoder()
        return encoder, "onnxruntime-minilm"
    except Exception as onnx_err:
        print(f"ONNX encoder unavailable ({onnx_err}); falling back to SentenceTransformer...")
        from sentence_transformers import SentenceTransformer

        return SentenceTransformer("all-MiniLM-L6-v2", device="cpu"), "sentence-transformers"


def _load_user_tower(asset_dir: str):
    """
    Loads pure-NumPy User Tower weights when available, falling back to Keras .keras model.
    """
    npz_path = os.path.join(asset_dir, "user_tower_weights.npz")
    if os.path.exists(npz_path):
        return NumpyUserTower(npz_path), "numpy-user-tower"

    keras_path = os.path.join(asset_dir, "two_tower_model.keras")
    if not os.path.exists(keras_path):
        keras_path = os.path.join(PROCESSED_DATA_DIR, "two_tower_model.keras")
    if not os.path.exists(keras_path):
        raise FileNotFoundError(
            f"Neither {npz_path} nor {keras_path} found for User Tower inference."
        )

    import tensorflow as tf

    two_tower_model = tf.keras.models.load_model(keras_path)
    user_output = two_tower_model.get_layer("user_final").output
    user_input = two_tower_model.inputs[0]
    return tf.keras.models.Model(inputs=user_input, outputs=user_output), "keras-user-tower"


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Startup and shutdown handler for loading lightweight recommendation assets.
    """
    startup_t0 = time.perf_counter()
    asset_dir = _resolve_asset_dir()
    mappings_dir = os.path.join(asset_dir, "mappings")
    print(f"Loading recommendation assets from '{asset_dir}'...")

    # 1. Load book catalog
    catalog_path = os.path.join(asset_dir, "books_catalog.parquet")
    books_catalog = pd.read_parquet(catalog_path)

    # Load 384-d title vectors (from compressed npz or legacy parquet column)
    title_npz_path = os.path.join(asset_dir, "title_vectors.npz")
    if os.path.exists(title_npz_path):
        title_vectors = np.load(title_npz_path)["title_vectors"].astype("float32")
    elif "title_vector" in books_catalog.columns:
        title_vectors = np.stack(books_catalog["title_vector"].values).astype("float32")
    else:
        raise FileNotFoundError("Title vectors not found in artifacts or catalog.")

    # Build 384-d FAISS index for sub-millisecond semantic search
    title_index = BookSearchIndex(dimension=title_vectors.shape[1])
    title_index.build(title_vectors)

    # 2. Load 64-d book embeddings & FAISS index
    embeddings_path = os.path.join(asset_dir, "book_embeddings.npy")
    book_embeddings = np.load(embeddings_path).astype("float32")

    index_path = os.path.join(asset_dir, "books.index")
    search_index = BookSearchIndex(dimension=64)
    if os.path.exists(index_path):
        search_index.load(index_path)
    else:
        search_index.build_and_save(book_embeddings, index_path)

    # 3. Load User Tower predictor (NumPy in production, Keras fallback)
    user_tower_model, user_backend = _load_user_tower(asset_dir)

    # 4. Load semantic query encoder (ONNX MiniLM in production)
    sentence_model, semantic_backend = _load_semantic_encoder()

    # 5. Load mappings & optional metadata
    with open(os.path.join(mappings_dir, "user_mapping.json"), "r", encoding="utf-8") as f:
        user_mapping = json.load(f)
    with open(os.path.join(mappings_dir, "book_mapping.json"), "r", encoding="utf-8") as f:
        book_mapping = json.load(f)

    sample_users = []
    sample_users_path = os.path.join(asset_dir, "sample_users.json")
    if os.path.exists(sample_users_path):
        with open(sample_users_path, "r", encoding="utf-8") as f:
            sample_users = json.load(f)

    model_metrics = {}
    metrics_path = os.path.join(asset_dir, "model_metrics.json")
    if os.path.exists(metrics_path):
        with open(metrics_path, "r", encoding="utf-8") as f:
            model_metrics = json.load(f)

    assets["books_catalog"] = books_catalog
    assets["title_vectors"] = title_vectors
    assets["title_index"] = title_index
    assets["book_embeddings"] = book_embeddings
    assets["search_index"] = search_index
    assets["user_tower_model"] = user_tower_model
    assets["sentence_model"] = sentence_model
    assets["user_mapping"] = user_mapping
    assets["book_mapping"] = book_mapping
    assets["book_id_to_index"] = pd.Series(
        books_catalog.index, index=books_catalog["book_id"]
    ).to_dict()
    assets["sample_users"] = sample_users
    assets["model_metrics"] = model_metrics
    assets["backend"] = f"{user_backend} + {semantic_backend}"
    assets["started_at"] = time.time()

    load_ms = (time.perf_counter() - startup_t0) * 1000
    print(f"All recommendation assets loaded in {load_ms:.1f} ms ({assets['backend']})")
    yield
    print("Shutting down and clearing assets...")
    assets.clear()


app = FastAPI(
    title="Goodreads Book Recommendation System",
    description="Two-Tower Neural Network + ONNX Semantic Search + FAISS Vector Retrieval API",
    version="2.0.0",
    lifespan=lifespan,
)

# Enable CORS so external frontends (e.g., Vercel) can query the Render API seamlessly
allowed_origins = os.getenv("ALLOWED_ORIGINS", "*").split(",")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in allowed_origins],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _safe_float(val, default: float = 0.0) -> float:
    try:
        num = float(val)
        return default if math.isnan(num) or math.isinf(num) else num
    except (TypeError, ValueError):
        return default


def _safe_str(val, default: str = "") -> str:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return default
    text = str(val)
    return default if text.lower() == "nan" else text


def format_book_response(idx: int, score: float, rank: int) -> dict:
    """
    Formats a catalog row into a JSON-safe response dictionary.
    """
    row = assets["books_catalog"].iloc[int(idx)]
    result = {
        "rank": int(rank),
        "book_id": int(row["book_id"]),
        "title": _safe_str(row.get("title"), "Untitled"),
        "authors": _safe_str(row.get("authors"), "Unknown Author"),
        "genre": _safe_str(row.get("main_category"), "Fiction"),
        "average_rating": _safe_float(row.get("average_rating"), 0.0),
        "image_url": _safe_str(row.get("image_url"), ""),
        "score": _safe_float(score, 0.0),
    }
    if "original_publication_year" in row and not pd.isna(row["original_publication_year"]):
        result["year"] = int(row["original_publication_year"])
    if "ratings_count" in row and not pd.isna(row["ratings_count"]):
        result["ratings_count"] = int(row["ratings_count"])
    return result


@app.get("/health")
def health():
    """
    Liveness and readiness check for cloud platforms (Render / Docker).
    """
    catalog = assets.get("books_catalog")
    user_map = assets.get("user_mapping", {})
    started_at = assets.get("started_at")
    return {
        "status": "healthy",
        "service": "Goodreads Recommender",
        "books_indexed": int(len(catalog)) if catalog is not None else 0,
        "users_mapped": int(max(0, len(user_map) - 2)) if user_map else 0,
        "backend": assets.get("backend", "mock/test"),
        "uptime_seconds": round(time.time() - started_at, 1) if started_at else 0.0,
    }


@app.get("/api/stats")
def get_stats():
    """
    Returns model architecture specifications, dataset coverage, and offline evaluation metrics.
    """
    catalog = assets.get("books_catalog")
    metrics = dict(assets.get("model_metrics", {}))
    genres = sorted(catalog["main_category"].dropna().unique().tolist()) if catalog is not None else []
    return {
        "metrics": metrics,
        "genres": genres,
        "backend": assets.get("backend", "mock/test"),
    }


@app.get("/api/samples")
def get_samples():
    """
    Returns verified active sample users and featured catalog books for UI quick-actions.
    """
    catalog = assets.get("books_catalog")
    featured_ids = [2, 7, 5, 13, 1, 18]
    featured_books = []
    book_id_to_index = assets.get("book_id_to_index", {})

    if catalog is not None:
        for bid in featured_ids:
            if bid in book_id_to_index:
                featured_books.append(format_book_response(book_id_to_index[bid], 1.0, 0))
            if len(featured_books) >= 4:
                break
        if not featured_books and len(catalog) > 0:
            for idx in range(min(4, len(catalog))):
                featured_books.append(format_book_response(idx, 1.0, 0))

    return {
        "users": assets.get("sample_users", []),
        "books": featured_books,
    }


@app.get("/api/books")
def search_catalog_books(
    q: str = Query("", description="Title or author substring"),
    genre: Optional[str] = Query(None, description="Optional genre filter"),
    limit: int = Query(10, ge=1, le=30),
):
    """
    Fast catalog search for book picker / autocomplete in the Similar Books view.
    """
    catalog = assets.get("books_catalog")
    if catalog is None:
        return {"results": []}

    df = catalog
    if genre and genre.strip() and genre.lower() != "all":
        df = df[df["main_category"].str.lower() == genre.strip().lower()]

    query = q.strip().lower()
    if query:
        title_match = df["title"].astype(str).str.lower().str.contains(query, regex=False)
        author_match = df["authors"].astype(str).str.lower().str.contains(query, regex=False)
        df = df[title_match | author_match]

    if "ratings_count" in df.columns:
        df = df.sort_values("ratings_count", ascending=False)
    else:
        df = df.sort_values("average_rating", ascending=False)

    results = [
        format_book_response(idx, _safe_float(row.get("average_rating"), 0.0), rank + 1)
        for rank, (idx, row) in enumerate(df.head(limit).iterrows())
    ]
    return {"results": results}


@app.post("/api/search")
def search_books(req: SearchRequest):
    """
    Semantic Text Search: Encodes query via MiniLM and ranks books by cosine similarity.
    """
    t0 = time.perf_counter()
    try:
        query_vector = (
            assets["sentence_model"]
            .encode(req.query, convert_to_numpy=True)
            .reshape(1, -1)
            .astype("float32")
        )

        catalog = assets["books_catalog"]
        genre_filter = req.genre.strip() if req.genre else ""

        if "title_index" in assets and not genre_filter:
            scores, indices = assets["title_index"].search(query_vector[0], top_k=req.top_k)
            results = [
                format_book_response(idx, score, rank + 1)
                for rank, (score, idx) in enumerate(zip(scores, indices))
                if idx >= 0
            ]
        elif "title_index" in assets and genre_filter:
            # Retrieve broader candidate pool from FAISS, then filter by genre
            pool_k = min(len(catalog), max(req.top_k * 20, 400))
            scores, indices = assets["title_index"].search(query_vector[0], top_k=pool_k)
            results = []
            for score, idx in zip(scores, indices):
                if idx < 0:
                    continue
                if str(catalog.iloc[int(idx)]["main_category"]).lower() == genre_filter.lower():
                    results.append(format_book_response(idx, score, len(results) + 1))
                    if len(results) >= req.top_k:
                        break
        else:
            # Backward-compatible path when unit tests mock title_vectors directly
            norms = np.linalg.norm(assets["title_vectors"], axis=1, keepdims=True)
            norm_titles = assets["title_vectors"] / (norms + 1e-10)
            query_norm = np.linalg.norm(query_vector)
            norm_query = query_vector / (query_norm + 1e-10)
            similarities = np.dot(norm_titles, norm_query.T).flatten()
            top_indices = np.argsort(similarities)[::-1]
            results = []
            for idx in top_indices:
                if genre_filter and str(catalog.iloc[int(idx)]["main_category"]).lower() != genre_filter.lower():
                    continue
                results.append(format_book_response(idx, similarities[idx], len(results) + 1))
                if len(results) >= req.top_k:
                    break

        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        return {"query": req.query, "latency_ms": latency_ms, "results": results}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/recommend/similar")
def recommend_similar(req: SimilarRequest):
    """
    Item-to-Item similar book search using 64-d Book Tower embeddings & FAISS.
    """
    t0 = time.perf_counter()
    book_id_to_index = assets["book_id_to_index"]

    if req.book_id not in book_id_to_index:
        raise HTTPException(
            status_code=404, detail=f"Book ID {req.book_id} not found in catalog."
        )

    try:
        idx = book_id_to_index[req.book_id]
        embedding = assets["book_embeddings"][idx]
        scores, indices = assets["search_index"].search(embedding, top_k=req.top_k + 1)

        results = []
        rank = 1
        for score, sim_idx in zip(scores, indices):
            if sim_idx == idx or sim_idx < 0:
                continue
            if rank > req.top_k:
                break
            results.append(format_book_response(sim_idx, score, rank))
            rank += 1

        query_book = format_book_response(idx, 1.0, 0)
        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        return {
            "query_book": query_book,
            "latency_ms": latency_ms,
            "results": results,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/recommend/personalized")
def recommend_personalized(req: RecommendRequest):
    """
    User-to-Item personalized recommendations using User Tower + FAISS retrieval.
    """
    t0 = time.perf_counter()
    user_mapping = assets["user_mapping"]

    user_key = str(req.user_id)
    if user_key in user_mapping:
        mapped_user_id = user_mapping[user_key]
        is_cold = False
    else:
        mapped_user_id = user_mapping["<UNKNOWN>"]
        is_cold = True

    try:
        user_input_array = np.array([mapped_user_id], dtype="int32")
        user_embedding = assets["user_tower_model"].predict(user_input_array)[0]
        scores, indices = assets["search_index"].search(user_embedding, top_k=req.top_k)

        results = [
            format_book_response(idx, score, rank + 1)
            for rank, (score, idx) in enumerate(zip(scores, indices))
            if idx >= 0
        ]

        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        return {
            "user_id": req.user_id,
            "cold_start": is_cold,
            "latency_ms": latency_ms,
            "results": results,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    """
    Interactive Goodreads Neural Recommendation Engine web dashboard.
    """
    api_base_url = os.getenv("PUBLIC_API_URL", "")
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={"api_base_url": api_base_url},
    )
