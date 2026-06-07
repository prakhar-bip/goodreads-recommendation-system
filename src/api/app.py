import os
import json
import pandas as pd
import numpy as np
import tensorflow as tf
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field
from contextlib import asynccontextmanager
from sentence_transformers import SentenceTransformer
from src.api.search import BookSearchIndex

# Configuration of paths
PROCESSED_DATA_DIR = os.path.join("data", "processed")
MAPPINGS_DIR = os.path.join(PROCESSED_DATA_DIR, "mappings")
MODEL_PATH = os.path.join(PROCESSED_DATA_DIR, "two_tower_model.keras")
CATALOG_PATH = os.path.join(PROCESSED_DATA_DIR, "books_catalog.parquet")
EMBEDDINGS_PATH = os.path.join(PROCESSED_DATA_DIR, "book_embeddings.npy")
INDEX_PATH = os.path.join(PROCESSED_DATA_DIR, "books.index")

# Global variables to hold loaded assets
assets = {}

# Pydantic models for API validation
class SearchRequest(BaseModel):
    query: str = Field(..., description="Text query to search for books")
    top_k: int = Field(10, ge=1, le=50)

class SimilarRequest(BaseModel):
    book_id: int = Field(..., description="Goodreads Book ID to find similar books for")
    top_k: int = Field(10, ge=1, le=50)

class RecommendRequest(BaseModel):
    user_id: int = Field(..., description="User ID to get personalized recommendations for")
    top_k: int = Field(10, ge=1, le=50)

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Startup and shutdown event handler for loading model assets.
    """
    print("Loading recommendation assets at startup...")
    
    # 1. Load book catalog
    if not os.path.exists(CATALOG_PATH):
        raise FileNotFoundError(f"Books catalog not found at {CATALOG_PATH}. Run generate_embeddings.py first.")
    books_catalog = pd.read_parquet(CATALOG_PATH)
    # Store title vectors as a stacked numpy array for fast memory search
    title_vectors = np.stack(books_catalog['title_vector'].values).astype('float32')
    
    # 2. Load embeddings & build/load FAISS index
    if not os.path.exists(EMBEDDINGS_PATH):
        raise FileNotFoundError(f"Book embeddings not found at {EMBEDDINGS_PATH}. Run generate_embeddings.py first.")
    book_embeddings = np.load(EMBEDDINGS_PATH)
    
    search_index = BookSearchIndex(dimension=64)
    if os.path.exists(INDEX_PATH):
        search_index.load(INDEX_PATH)
    else:
        # Build index on the fly if it doesn't exist
        search_index.build_and_save(book_embeddings, INDEX_PATH)
        
    # 3. Load Two-Tower Keras model
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Trained model not found at {MODEL_PATH}. Run training first.")
    two_tower_model = tf.keras.models.load_model(MODEL_PATH)
    
    # Extract User Tower sub-model
    user_output = two_tower_model.get_layer('user_final').output
    user_input = two_tower_model.inputs[0]
    user_tower_model = tf.keras.models.Model(inputs=user_input, outputs=user_output)
    
    # 4. Load SentenceTransformer for semantic query encoding
    # Check if GPU is available
    device = 'cuda' if tf.config.list_physical_devices('GPU') else 'cpu'
    sentence_model = SentenceTransformer('all-MiniLM-L6-v2', device=device)
    
    # 5. Load mappings
    with open(os.path.join(MAPPINGS_DIR, "user_mapping.json"), 'r') as f:
        user_mapping = json.load(f)
    with open(os.path.join(MAPPINGS_DIR, "book_mapping.json"), 'r') as f:
        book_mapping = json.load(f)
        
    # Keep assets in global dictionary
    assets['books_catalog'] = books_catalog
    assets['title_vectors'] = title_vectors
    assets['book_embeddings'] = book_embeddings
    assets['search_index'] = search_index
    assets['user_tower_model'] = user_tower_model
    assets['sentence_model'] = sentence_model
    assets['user_mapping'] = user_mapping
    assets['book_mapping'] = book_mapping
    
    # Map catalog book_id to index for direct item-to-item lookups
    assets['book_id_to_index'] = pd.Series(books_catalog.index, index=books_catalog['book_id']).to_dict()
    
    print("All recommendation assets loaded successfully!")
    yield
    print("Shutting down and clearing assets...")
    assets.clear()

# Initialize FastAPI App
app = FastAPI(
    title="Goodreads Book Recommendation System",
    description="FastAPI Two-Tower Neural Network recommendation API with FAISS Vector search",
    version="1.0.0",
    lifespan=lifespan
)

def format_book_response(idx: int, score: float, rank: int) -> dict:
    """
    Helper to format a book catalog row into a clean response dictionary.
    """
    row = assets['books_catalog'].iloc[idx]
    return {
        "rank": rank,
        "book_id": int(row['book_id']),
        "title": str(row['title']),
        "authors": str(row['authors']),
        "genre": str(row['main_category']),
        "average_rating": float(row['average_rating']),
        "image_url": str(row['image_url']),
        "score": float(score)
    }

@app.get("/health")
def health():
    """
    Uptime check.
    """
    return {"status": "healthy", "service": "Goodreads Recommender"}

@app.post("/api/search")
def search_books(req: SearchRequest):
    """
    Semantic Text Search: Encode query with SentenceTransformer and compute
    cosine similarity against all book title vectors.
    """
    try:
        # Encode query
        query_vector = assets['sentence_model'].encode(
            req.query, 
            convert_to_numpy=True
        ).reshape(1, -1)
        
        # Calculate cosine similarity with all titles in catalog
        # Normalize title vectors and query vector
        norms = np.linalg.norm(assets['title_vectors'], axis=1, keepdims=True)
        norm_titles = assets['title_vectors'] / (norms + 1e-10)
        
        query_norm = np.linalg.norm(query_vector)
        norm_query = query_vector / (query_norm + 1e-10)
        
        # Compute dot products (cosine similarity)
        similarities = np.dot(norm_titles, norm_query.T).flatten()
        
        # Get top K
        top_indices = np.argsort(similarities)[::-1][:req.top_k]
        
        results = []
        for rank, idx in enumerate(top_indices):
            results.append(format_book_response(idx, similarities[idx], rank + 1))
            
        return {"query": req.query, "results": results}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/recommend/similar")
def recommend_similar(req: SimilarRequest):
    """
    Item-to-Item similar book search using Book Tower embeddings & FAISS.
    """
    book_id_to_index = assets['book_id_to_index']
    
    if req.book_id not in book_id_to_index:
        # Fallback search by title
        raise HTTPException(status_code=404, detail=f"Book ID {req.book_id} not found in catalog.")
        
    try:
        # Retrieve embedding
        idx = book_id_to_index[req.book_id]
        embedding = assets['book_embeddings'][idx]
        
        # Search index (request top_k + 1 to exclude the query book itself)
        scores, indices = assets['search_index'].search(embedding, top_k=req.top_k + 1)
        
        results = []
        rank = 1
        for score, sim_idx in zip(scores, indices):
            if sim_idx == idx:
                continue  # Skip query book
            if rank > req.top_k:
                break
            results.append(format_book_response(sim_idx, score, rank))
            rank += 1
            
        query_book = format_book_response(idx, 1.0, 0)
        return {"query_book": query_book, "results": results}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/recommend/personalized")
def recommend_personalized(req: RecommendRequest):
    """
    User-to-Item personalized recommendations: Predict user preferences
    using User Tower and retrieve nearest books using FAISS.
    """
    user_mapping = assets['user_mapping']
    
    # Handle unknown users (Cold Start fallback to mapping '<UNKNOWN>')
    user_key = str(req.user_id)
    if user_key in user_mapping:
        mapped_user_id = user_mapping[user_key]
        is_cold = False
    else:
        mapped_user_id = user_mapping['<UNKNOWN>']
        is_cold = True
        
    try:
        # Run User Tower forward pass to get user embedding
        user_input_array = np.array([mapped_user_id], dtype='int32')
        user_embedding = assets['user_tower_model'].predict(user_input_array)[0]
        
        # Search FAISS index
        scores, indices = assets['search_index'].search(user_embedding, top_k=req.top_k)
        
        results = []
        for rank, (score, idx) in enumerate(zip(scores, indices)):
            results.append(format_book_response(idx, score, rank + 1))
            
        return {
            "user_id": req.user_id,
            "cold_start": is_cold,
            "results": results
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/", response_class=HTMLResponse)
def home():
    """
    Premium web interface dashboard (modern dark glassmorphism).
    """
    html_content = """
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>Goodreads Book Recommender - Neural Search & Two-Tower Engine</title>
        <!-- Google Fonts: Outfit and Inter -->
        <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600&family=Outfit:wght@300;400;500;600;700;800&display=swap" rel="stylesheet">
        <style>
            :root {
                --bg-gradient: radial-gradient(circle at top left, #0b0f19 0%, #111827 50%, #030712 100%);
                --glass-bg: rgba(17, 24, 39, 0.7);
                --glass-border: rgba(255, 255, 255, 0.08);
                --glass-highlight: rgba(255, 255, 255, 0.03);
                --accent-primary: #818cf8; /* Indigo */
                --accent-secondary: #2dd4bf; /* Teal */
                --accent-glow: rgba(129, 140, 248, 0.25);
                --text-main: #f3f4f6;
                --text-muted: #9ca3af;
                --text-bright: #ffffff;
                --card-hover: rgba(255, 255, 255, 0.06);
                --card-shadow: 0 10px 30px rgba(0, 0, 0, 0.5);
                --success-green: #34d399;
            }

            * {
                box-sizing: border-box;
                margin: 0;
                padding: 0;
            }

            body {
                background: var(--bg-gradient);
                color: var(--text-main);
                font-family: 'Inter', sans-serif;
                min-height: 100vh;
                padding: 40px 20px;
                display: flex;
                flex-direction: column;
                align-items: center;
                overflow-x: hidden;
            }

            h1, h2, h3, h4, .font-display {
                font-family: 'Outfit', sans-serif;
            }

            .container {
                width: 100%;
                max-width: 1200px;
                display: flex;
                flex-direction: column;
                gap: 30px;
            }

            header {
                text-align: center;
                margin-bottom: 10px;
            }

            header h1 {
                font-size: 3.2rem;
                font-weight: 800;
                background: linear-gradient(135deg, #c7d2fe 0%, #818cf8 50%, #2dd4bf 100%);
                -webkit-background-clip: text;
                -webkit-text-fill-color: transparent;
                margin-bottom: 12px;
                letter-spacing: -0.05em;
                filter: drop-shadow(0 4px 12px rgba(129, 140, 248, 0.15));
            }

            header p {
                font-size: 1.25rem;
                color: var(--text-muted);
                font-weight: 300;
                max-width: 700px;
                margin: 0 auto;
                line-height: 1.5;
            }

            .badge-banner {
                display: inline-flex;
                align-items: center;
                gap: 8px;
                background: rgba(129, 140, 248, 0.1);
                border: 1px solid rgba(129, 140, 248, 0.2);
                padding: 6px 16px;
                border-radius: 9999px;
                color: var(--accent-primary);
                font-size: 0.85rem;
                font-weight: 600;
                margin-bottom: 20px;
                text-transform: uppercase;
                letter-spacing: 0.05em;
            }

            /* Main Layout Grid */
            .main-grid {
                display: grid;
                grid-template-columns: 1fr;
                gap: 30px;
            }

            @media (min-width: 1024px) {
                .main-grid {
                    grid-template-columns: 7fr 3fr;
                }
            }

            /* Controls Panel */
            .panel {
                background: var(--glass-bg);
                border: 1px solid var(--glass-border);
                backdrop-filter: blur(20px);
                -webkit-backdrop-filter: blur(20px);
                border-radius: 24px;
                padding: 30px;
                box-shadow: var(--card-shadow);
                position: relative;
                overflow: hidden;
            }

            .panel::before {
                content: '';
                position: absolute;
                top: 0;
                left: 0;
                right: 0;
                height: 1px;
                background: linear-gradient(90deg, rgba(255,255,255,0) 0%, rgba(255,255,255,0.1) 50%, rgba(255,255,255,0) 100%);
            }

            /* Tabs Navigation */
            .tabs {
                display: flex;
                gap: 10px;
                margin-bottom: 25px;
                border-bottom: 1px solid var(--glass-border);
                padding-bottom: 15px;
                overflow-x: auto;
            }

            .tab-btn {
                background: transparent;
                border: none;
                color: var(--text-muted);
                font-size: 1.05rem;
                font-weight: 600;
                cursor: pointer;
                padding: 10px 20px;
                border-radius: 12px;
                transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
                white-space: nowrap;
                display: flex;
                align-items: center;
                gap: 8px;
            }

            .tab-btn:hover {
                color: var(--text-main);
                background: rgba(255, 255, 255, 0.03);
            }

            .tab-btn.active {
                color: var(--text-bright);
                background: rgba(129, 140, 248, 0.15);
                border: 1px solid rgba(129, 140, 248, 0.3);
                box-shadow: 0 0 20px var(--accent-glow);
            }

            /* Inputs & Forms */
            .form-section {
                margin-top: 15px;
            }

            .search-form {
                display: flex;
                gap: 15px;
            }

            .input-group {
                flex-grow: 1;
                position: relative;
            }

            input {
                width: 100%;
                background: rgba(0, 0, 0, 0.3);
                border: 1px solid var(--glass-border);
                padding: 18px 24px;
                border-radius: 16px;
                color: var(--text-main);
                font-size: 1.1rem;
                outline: none;
                transition: all 0.3s ease;
                box-shadow: inset 0 2px 4px rgba(0, 0, 0, 0.2);
            }

            input:focus {
                border-color: var(--accent-primary);
                box-shadow: 0 0 20px var(--accent-glow), inset 0 2px 4px rgba(0, 0, 0, 0.2);
                background: rgba(0, 0, 0, 0.4);
            }

            button.submit-btn {
                background: linear-gradient(135deg, var(--accent-primary) 0%, #6366f1 100%);
                color: #0c0e17;
                font-weight: 700;
                font-size: 1.1rem;
                border: none;
                padding: 0 35px;
                border-radius: 16px;
                cursor: pointer;
                transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
                box-shadow: 0 4px 20px var(--accent-glow);
                display: flex;
                align-items: center;
                justify-content: center;
                gap: 8px;
            }

            button.submit-btn:hover {
                transform: translateY(-2px);
                box-shadow: 0 6px 25px rgba(129, 140, 248, 0.4);
                filter: brightness(1.1);
            }

            button.submit-btn:active {
                transform: translateY(0);
            }

            /* Descriptive Section underneath Inputs */
            .tab-desc {
                margin-top: 12px;
                font-size: 0.92rem;
                color: var(--text-muted);
                line-height: 1.4;
                display: flex;
                align-items: center;
                gap: 8px;
            }

            /* Suggestion Chips & Cards */
            .suggestions-container {
                margin-top: 25px;
                padding-top: 20px;
                border-top: 1px dashed var(--glass-border);
            }

            .suggestions-title {
                font-size: 0.95rem;
                color: var(--text-muted);
                text-transform: uppercase;
                letter-spacing: 0.05em;
                margin-bottom: 12px;
                font-weight: 600;
                display: flex;
                align-items: center;
                gap: 6px;
            }

            /* Search Chips */
            .chips-grid {
                display: flex;
                flex-wrap: wrap;
                gap: 10px;
            }

            .chip {
                background: rgba(255, 255, 255, 0.03);
                border: 1px solid var(--glass-border);
                color: var(--text-muted);
                padding: 8px 16px;
                border-radius: 9999px;
                font-size: 0.9rem;
                cursor: pointer;
                transition: all 0.2s ease;
                display: flex;
                align-items: center;
                gap: 6px;
            }

            .chip:hover {
                background: rgba(129, 140, 248, 0.1);
                border-color: rgba(129, 140, 248, 0.4);
                color: var(--text-main);
                transform: translateY(-1px);
            }

            /* User Profile Cards */
            .users-grid {
                display: grid;
                grid-template-columns: repeat(auto-fill, minmax(210px, 1fr));
                gap: 12px;
            }

            .user-card {
                background: rgba(255, 255, 255, 0.02);
                border: 1px solid var(--glass-border);
                border-radius: 12px;
                padding: 12px 16px;
                cursor: pointer;
                transition: all 0.3s ease;
                display: flex;
                flex-direction: column;
                gap: 6px;
            }

            .user-card:hover {
                background: rgba(129, 140, 248, 0.08);
                border-color: rgba(129, 140, 248, 0.3);
                transform: translateY(-2px);
            }

            .user-card-header {
                display: flex;
                justify-content: space-between;
                align-items: center;
            }

            .user-id-badge {
                font-size: 0.85rem;
                font-weight: 700;
                color: var(--accent-primary);
                font-family: 'Outfit', sans-serif;
            }

            .user-tag {
                font-size: 0.75rem;
                background: rgba(255,255,255,0.05);
                padding: 2px 6px;
                border-radius: 4px;
                color: var(--text-muted);
            }

            .user-desc {
                font-size: 0.85rem;
                color: var(--text-muted);
                line-height: 1.3;
            }

            .user-history {
                font-size: 0.75rem;
                color: var(--accent-secondary);
                font-style: italic;
                margin-top: 4px;
            }

            /* Book Cards (Suggestions) */
            .books-suggest-grid {
                display: grid;
                grid-template-columns: repeat(auto-fill, minmax(240px, 1fr));
                gap: 12px;
            }

            .book-suggest-card {
                background: rgba(255, 255, 255, 0.02);
                border: 1px solid var(--glass-border);
                border-radius: 12px;
                padding: 12px;
                cursor: pointer;
                transition: all 0.3s ease;
                display: flex;
                gap: 12px;
                align-items: center;
            }

            .book-suggest-card:hover {
                background: rgba(45, 212, 191, 0.08);
                border-color: rgba(45, 212, 191, 0.3);
                transform: translateY(-2px);
            }

            .book-suggest-cover {
                width: 45px;
                height: 65px;
                object-fit: cover;
                border-radius: 4px;
                box-shadow: 0 2px 6px rgba(0,0,0,0.3);
            }

            .book-suggest-info {
                flex-grow: 1;
                min-width: 0;
            }

            .book-suggest-title {
                font-size: 0.88rem;
                font-weight: 600;
                color: var(--text-main);
                white-space: nowrap;
                overflow: hidden;
                text-overflow: ellipsis;
            }

            .book-suggest-author {
                font-size: 0.78rem;
                color: var(--text-muted);
                white-space: nowrap;
                overflow: hidden;
                text-overflow: ellipsis;
            }

            .book-suggest-id {
                font-size: 0.75rem;
                color: var(--accent-secondary);
                font-weight: 500;
                margin-top: 2px;
            }

            /* Explain/Architecture Sidebar Card */
            .sidebar-panel {
                display: flex;
                flex-direction: column;
                gap: 20px;
            }

            .model-explain-card {
                background: rgba(255, 255, 255, 0.02);
                border: 1px solid var(--glass-border);
                border-radius: 20px;
                padding: 24px;
            }

            .explain-title {
                font-size: 1.1rem;
                font-weight: 700;
                margin-bottom: 12px;
                color: var(--text-bright);
                display: flex;
                align-items: center;
                gap: 8px;
            }

            .explain-text {
                font-size: 0.88rem;
                color: var(--text-muted);
                line-height: 1.5;
                margin-bottom: 12px;
            }

            /* Architecture Steps Visualizer */
            .arch-pipeline {
                margin-top: 15px;
                display: flex;
                flex-direction: column;
                gap: 12px;
            }

            .arch-step {
                background: rgba(0, 0, 0, 0.2);
                border: 1px solid rgba(255,255,255,0.03);
                border-radius: 10px;
                padding: 10px 14px;
                font-size: 0.82rem;
                position: relative;
                display: flex;
                align-items: center;
                gap: 10px;
            }

            .arch-step-num {
                width: 22px;
                height: 22px;
                background: var(--accent-primary);
                color: #0c0e17;
                border-radius: 50%;
                display: flex;
                align-items: center;
                justify-content: center;
                font-weight: 700;
                font-size: 0.78rem;
            }

            .arch-step.active {
                border-color: var(--accent-primary);
                background: rgba(129, 140, 248, 0.05);
            }

            .arch-step.active .arch-step-num {
                background: var(--accent-primary);
                box-shadow: 0 0 10px var(--accent-glow);
            }

            /* Loader (Step-by-Step Info) */
            .loader-overlay {
                display: none;
                flex-direction: column;
                align-items: center;
                justify-content: center;
                margin: 40px 0;
                gap: 15px;
            }

            .loader-bar {
                width: 200px;
                height: 4px;
                background: rgba(255, 255, 255, 0.1);
                border-radius: 2px;
                overflow: hidden;
                position: relative;
            }

            .loader-bar-fill {
                height: 100%;
                background: linear-gradient(90deg, var(--accent-primary), var(--accent-secondary));
                width: 0%;
                border-radius: 2px;
                animation: loading-progress 2s cubic-bezier(0.4, 0, 0.2, 1) infinite;
            }

            @keyframes loading-progress {
                0% { width: 0%; left: 0%; }
                50% { width: 70%; left: 15%; }
                100% { width: 100%; left: 100%; }
            }

            .loader-status {
                font-size: 0.9rem;
                color: var(--accent-primary);
                font-weight: 500;
                text-align: center;
                height: 1.2em;
            }

            /* Query Reference Card */
            .query-card {
                background: rgba(129, 140, 248, 0.04);
                border: 1px solid rgba(129, 140, 248, 0.15);
                border-radius: 16px;
                padding: 20px;
                margin-top: 10px;
                display: none;
                align-items: center;
                gap: 20px;
                animation: fadeIn 0.4s ease;
            }

            .query-card img {
                height: 90px;
                border-radius: 8px;
                box-shadow: 0 4px 12px rgba(0,0,0,0.4);
            }

            .query-card-info {
                flex-grow: 1;
            }

            /* Results Section */
            .results-header-container {
                display: none;
                justify-content: space-between;
                align-items: center;
                margin-top: 15px;
                border-bottom: 1px solid var(--glass-border);
                padding-bottom: 12px;
                animation: fadeIn 0.4s ease;
            }

            .results-title {
                font-size: 1.4rem;
                font-weight: 700;
                color: var(--text-bright);
            }

            .results-meta {
                font-size: 0.85rem;
                color: var(--text-muted);
            }

            .results-grid {
                display: grid;
                grid-template-columns: repeat(auto-fill, minmax(280px, 1fr));
                gap: 25px;
                width: 100%;
                margin-top: 20px;
            }

            /* Book Cards */
            .book-card {
                background: var(--glass-bg);
                border: 1px solid var(--glass-border);
                border-radius: 20px;
                padding: 24px;
                display: flex;
                flex-direction: column;
                align-items: center;
                text-align: center;
                transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
                position: relative;
                overflow: hidden;
                box-shadow: var(--card-shadow);
            }

            .book-card:hover {
                transform: translateY(-8px);
                background: var(--card-hover);
                border-color: rgba(129, 140, 248, 0.3);
                box-shadow: 0 15px 35px rgba(0, 0, 0, 0.6), 0 0 25px rgba(129, 140, 248, 0.08);
            }

            .badge {
                position: absolute;
                top: 16px;
                left: 16px;
                background: rgba(129, 140, 248, 0.15);
                border: 1px solid rgba(129, 140, 248, 0.4);
                color: #c7d2fe;
                padding: 4px 10px;
                border-radius: 9999px;
                font-size: 0.8rem;
                font-weight: 700;
                font-family: 'Outfit', sans-serif;
            }

            .score-badge {
                position: absolute;
                top: 16px;
                right: 16px;
                background: rgba(45, 212, 191, 0.1);
                border: 1px solid rgba(45, 212, 191, 0.3);
                color: var(--accent-secondary);
                padding: 4px 10px;
                border-radius: 9999px;
                font-size: 0.8rem;
                font-weight: 700;
                font-family: 'Outfit', sans-serif;
            }

            .book-cover-container {
                position: relative;
                margin-top: 15px;
                margin-bottom: 20px;
                border-radius: 12px;
                overflow: hidden;
                box-shadow: 0 10px 25px rgba(0, 0, 0, 0.6);
                width: 130px;
                height: 195px;
            }

            .book-cover {
                width: 100%;
                height: 100%;
                object-fit: cover;
                transition: transform 0.4s ease;
            }

            .book-card:hover .book-cover {
                transform: scale(1.08);
            }

            .book-title {
                font-size: 1.15rem;
                font-weight: 700;
                margin-bottom: 8px;
                color: var(--text-bright);
                line-height: 1.4;
                height: 2.8em;
                display: -webkit-box;
                -webkit-line-clamp: 2;
                -webkit-box-orient: vertical;
                overflow: hidden;
                padding: 0 10px;
            }

            .book-author {
                font-size: 0.92rem;
                color: var(--text-muted);
                margin-bottom: 16px;
                font-weight: 400;
                white-space: nowrap;
                overflow: hidden;
                text-overflow: ellipsis;
                width: 100%;
                padding: 0 10px;
            }

            .book-meta {
                display: flex;
                justify-content: space-between;
                align-items: center;
                width: 100%;
                font-size: 0.85rem;
                border-top: 1px solid var(--glass-border);
                padding-top: 14px;
                margin-top: auto;
                color: var(--text-muted);
            }

            .category-badge {
                background: rgba(255, 255, 255, 0.05);
                padding: 3px 8px;
                border-radius: 6px;
                font-size: 0.8rem;
                color: var(--text-muted);
                max-width: 60%;
                overflow: hidden;
                text-overflow: ellipsis;
                white-space: nowrap;
            }

            .rating-container {
                display: flex;
                align-items: center;
                gap: 4px;
                font-weight: 600;
                color: var(--text-main);
            }

            .rating-star {
                color: #fbbf24;
            }

            /* Animations */
            @keyframes fadeIn {
                from { opacity: 0; transform: translateY(10px); }
                to { opacity: 1; transform: translateY(0); }
            }

            /* Footer */
            footer {
                text-align: center;
                margin-top: 60px;
                padding-top: 20px;
                border-top: 1px solid var(--glass-border);
                color: var(--text-muted);
                font-size: 0.85rem;
                display: flex;
                flex-direction: column;
                gap: 5px;
                width: 100%;
            }

            footer a {
                color: var(--accent-primary);
                text-decoration: none;
            }

            footer a:hover {
                text-decoration: underline;
            }
        </style>
    </head>
    <body>
        <div class="container">
            <div style="text-align: center;">
                <span class="badge-banner">✨ Graduate Portfolio Project</span>
            </div>
            
            <header>
                <h1>Goodreads Book Recommender</h1>
                <p>Interactive Neural Network recommendation engine utilizing a Two-Tower model, sentence embeddings, and local FAISS vector search.</p>
            </header>

            <div class="main-grid">
                <!-- Main Control Panel -->
                <div class="panel">
                    <div class="tabs">
                        <button class="tab-btn active" id="tab-search" onclick="switchTab('search')">
                            🔍 Semantic Search
                        </button>
                        <button class="tab-btn" id="tab-personalized" onclick="switchTab('personalized')">
                            👤 Personalized Recommendations
                        </button>
                        <button class="tab-btn" id="tab-similar" onclick="switchTab('similar')">
                            📚 Similar Books (Item-Item)
                        </button>
                    </div>

                    <!-- Semantic Search Form -->
                    <div id="search-section" class="form-section">
                        <form onsubmit="handleFormSubmit(event, '/api/search', 'query')" class="search-form">
                            <div class="input-group">
                                <input type="text" id="query-input" placeholder="Type a concept (e.g., 'gritty cyberpunk detective', 'magic schools and wizards')..." required>
                            </div>
                            <button type="submit" class="submit-btn">Search</button>
                        </form>
                        <div class="tab-desc">
                            💡 Type search queries expressing complex concepts, moods, or plotlines to run semantic search.
                        </div>

                        <!-- Suggestions -->
                        <div class="suggestions-container">
                            <div class="suggestions-title">💡 Try these Semantic Queries</div>
                            <div class="chips-grid">
                                <span class="chip" onclick="applySuggestion('query', 'magic school and wizards')">🪄 Wizard Academy</span>
                                <span class="chip" onclick="applySuggestion('query', 'gritty cyberpunk detective')">🕵️ Cyberpunk Noir</span>
                                <span class="chip" onclick="applySuggestion('query', 'space opera rebellion')">🚀 Galactic Rebellion</span>
                                <span class="chip" onclick="applySuggestion('query', 'forbidden historical romance')">🥀 Tragically Romantic</span>
                                <span class="chip" onclick="applySuggestion('query', 'post-apocalyptic dystopian survival')">🧟 Post-Apocalyptic Dystopia</span>
                                <span class="chip" onclick="applySuggestion('query', 'thought provoking philosophical sci-fi')">🧠 Philosophical Sci-Fi</span>
                            </div>
                        </div>
                    </div>

                    <!-- Personalized Recommendation Form -->
                    <div id="personalized-section" class="form-section" style="display: none;">
                        <form onsubmit="handleFormSubmit(event, '/api/recommend/personalized', 'user_id')" class="search-form">
                            <div class="input-group">
                                <input type="number" id="user_id-input" placeholder="Enter User ID (e.g., 23589, 40737, 25663, or 99999)..." required>
                            </div>
                            <button type="submit" class="submit-btn">Recommend</button>
                        </form>
                        <div class="tab-desc">
                            💡 Simulates a personalized recommendation by mapping the User ID into User Tower embeddings.
                        </div>

                        <!-- Suggestions -->
                        <div class="suggestions-container">
                            <div class="suggestions-title">👥 Click a Sample User Profile</div>
                            <div class="users-grid">
                                <div class="user-card" onclick="applySuggestion('user_id', 40737)">
                                    <div class="user-card-header">
                                        <span class="user-id-badge">User #40737</span>
                                        <span class="user-tag">Active</span>
                                    </div>
                                    <div class="user-desc">Prefers Mystery, Drama, & Historical Fiction.</div>
                                    <div class="user-history">Reads: Girl with Dragon Tattoo, Still Alice</div>
                                </div>
                                <div class="user-card" onclick="applySuggestion('user_id', 23589)">
                                    <div class="user-card-header">
                                        <span class="user-id-badge">User #23589</span>
                                        <span class="user-tag">Active</span>
                                    </div>
                                    <div class="user-desc">Enjoys Sci-Fi, Classics, & Adventure.</div>
                                    <div class="user-history">Reads: The Andromeda Strain, Sphere, Iliad</div>
                                </div>
                                <div class="user-card" onclick="applySuggestion('user_id', 25663)">
                                    <div class="user-card-header">
                                        <span class="user-id-badge">User #25663</span>
                                        <span class="user-tag">Active</span>
                                    </div>
                                    <div class="user-desc">Loves Classics, Drama, & Poetry.</div>
                                    <div class="user-history">Reads: Romeo & Juliet, Wuthering Heights</div>
                                </div>
                                <div class="user-card" onclick="applySuggestion('user_id', 99999)">
                                    <div class="user-card-header">
                                        <span class="user-id-badge">User #99999</span>
                                        <span class="user-tag" style="background: rgba(239, 68, 68, 0.15); color: #f87171;">Cold Start</span>
                                    </div>
                                    <div class="user-desc">Unseen User (Cold-Start recommendation fallback).</div>
                                    <div class="user-history">Default Collaborative Catalog Retrieval</div>
                                </div>
                            </div>
                        </div>
                    </div>

                    <!-- Similar Books Form -->
                    <div id="similar-section" class="form-section" style="display: none;">
                        <form onsubmit="handleFormSubmit(event, '/api/recommend/similar', 'book_id')" class="search-form">
                            <div class="input-group">
                                <input type="number" id="book_id-input" placeholder="Enter Goodreads Book ID (e.g., 2, 5, 7, 13)..." required>
                            </div>
                            <button type="submit" class="submit-btn">Find Similar</button>
                        </form>
                        <div class="tab-desc">
                            💡 Enter a Goodreads Book ID to perform item-to-item similarity search using book latent embeddings.
                        </div>

                        <!-- Suggestions -->
                        <div class="suggestions-container">
                            <div class="suggestions-title">📚 Click a Sample Book</div>
                            <div class="books-suggest-grid">
                                <div class="book-suggest-card" onclick="applySuggestion('book_id', 2)">
                                    <img class="book-suggest-cover" src="https://images.gr-assets.com/books/1447303603m/3.jpg" onerror="this.src='https://images.unsplash.com/photo-1543002588-bfa74002ed7e?w=80'">
                                    <div class="book-suggest-info">
                                        <div class="book-suggest-title">Harry Potter & Sorcerer's Stone</div>
                                        <div class="book-suggest-author">by J.K. Rowling</div>
                                        <div class="book-suggest-id">ID: 2</div>
                                    </div>
                                </div>
                                <div class="book-suggest-card" onclick="applySuggestion('book_id', 7)">
                                    <img class="book-suggest-cover" src="https://images.gr-assets.com/books/1372847507m/5907.jpg" onerror="this.src='https://images.unsplash.com/photo-1543002588-bfa74002ed7e?w=80'">
                                    <div class="book-suggest-info">
                                        <div class="book-suggest-title">The Hobbit</div>
                                        <div class="book-suggest-author">by J.R.R. Tolkien</div>
                                        <div class="book-suggest-id">ID: 7</div>
                                    </div>
                                </div>
                                <div class="book-suggest-card" onclick="applySuggestion('book_id', 5)">
                                    <img class="book-suggest-cover" src="https://images.gr-assets.com/books/1490528560m/46629.jpg" onerror="this.src='https://images.unsplash.com/photo-1543002588-bfa74002ed7e?w=80'">
                                    <div class="book-suggest-info">
                                        <div class="book-suggest-title">The Great Gatsby</div>
                                        <div class="book-suggest-author">by F. Scott Fitzgerald</div>
                                        <div class="book-suggest-id">ID: 5</div>
                                    </div>
                                </div>
                                <div class="book-suggest-card" onclick="applySuggestion('book_id', 13)">
                                    <img class="book-suggest-cover" src="https://images.gr-assets.com/books/1532714506m/375802.jpg" onerror="this.src='https://images.unsplash.com/photo-1543002588-bfa74002ed7e?w=80'">
                                    <div class="book-suggest-info">
                                        <div class="book-suggest-title">1984</div>
                                        <div class="book-suggest-author">by George Orwell</div>
                                        <div class="book-suggest-id">ID: 13</div>
                                    </div>
                                </div>
                            </div>
                        </div>
                    </div>
                </div>

                <!-- Explanation/Architecture Panel -->
                <div class="sidebar-panel">
                    <div class="model-explain-card" id="explain-card">
                        <!-- Filled dynamically based on currentTab -->
                    </div>
                </div>
            </div>

            <!-- Loader and pipeline step status -->
            <div class="loader-overlay" id="loader">
                <div class="loader-bar">
                    <div class="loader-bar-fill"></div>
                </div>
                <div class="loader-status" id="loader-status">Initializing neural query...</div>
            </div>

            <!-- Query Reference details (e.g. source similar book) -->
            <div class="query-card" id="query-book-card">
                <!-- Dynamically filled on similar book search -->
            </div>

            <!-- Recommendation Grid -->
            <div class="results-header-container" id="results-header-container">
                <h2 class="results-title" id="results-title">Recommendations</h2>
                <div class="results-meta" id="results-meta">12 results generated</div>
            </div>
            <div class="results-grid" id="results-grid">
                <!-- Dynamically filled with book cards -->
            </div>
        </div>

        <footer>
            <div>Goodreads Two-Tower Neural Network Recommendation Engine &copy; 2026</div>
            <div>Built with FastAPI, TensorFlow, SentenceTransformers, and FAISS.</div>
        </footer>

        <script>
            let currentTab = 'search';

            const explanations = {
                search: {
                    title: '🪄 How Semantic Search Works',
                    text: 'Semantic search matches books by concepts, genres, and themes rather than strict keyword match.',
                    steps: [
                        { num: 1, text: 'Query encoded into 384-d space via SentenceTransformer.' },
                        { num: 2, text: 'Loads target book titles from books_catalog.' },
                        { num: 3, text: 'Performs Cosine Similarity dot product on the GPU/CPU.' },
                        { num: 4, text: 'Sorts books descending and yields nearest matches.' }
                    ]
                },
                personalized: {
                    title: '👤 How Personalized Recommendations Work',
                    text: 'Generates user-specific suggestions by utilizing the trained Keras Two-Tower neural network.',
                    steps: [
                        { num: 1, text: 'User ID is mapped to continuous latent embeddings.' },
                        { num: 2, text: 'User Tower network performs forward pass -> 64-d vector.' },
                        { num: 3, text: 'Query 64-d vector against the pre-built FAISS index.' },
                        { num: 4, text: 'FAISS Flat IndexFlatIP returns Top K nearest neighbor books.' }
                    ]
                },
                similar: {
                    title: '📚 How Book Similarity Works',
                    text: 'Computes similarities between books in a collaborative neural embedding space.',
                    steps: [
                        { num: 1, text: 'Retrieves 64-d Book Tower embedding for selected book.' },
                        { num: 2, text: 'Loads FAISS index for high-dimensional vector search.' },
                        { num: 3, text: 'Runs Cosine/Inner Product distance check on FAISS index.' },
                        { num: 4, text: 'Retrieves nearest books in item-to-item taste space.' }
                    ]
                }
            };

            function updateExplanation() {
                const expl = explanations[currentTab];
                const card = document.getElementById('explain-card');
                
                let stepsHtml = '';
                expl.steps.forEach(step => {
                    stepsHtml += `
                        <div class="arch-step">
                            <span class="arch-step-num">${step.num}</span>
                            <span>${step.text}</span>
                        </div>
                    `;
                });

                card.innerHTML = `
                    <div class="explain-title">${expl.title}</div>
                    <p class="explain-text">${expl.text}</p>
                    <div style="font-size: 0.85rem; font-weight: 700; color: var(--accent-secondary); margin-bottom: 8px; text-transform: uppercase; letter-spacing: 0.05em;">Pipeline Execution:</div>
                    <div class="arch-pipeline">
                        ${stepsHtml}
                    </div>
                `;
            }

            // Trigger explanation on page load
            updateExplanation();

            function switchTab(tab) {
                currentTab = tab;
                document.querySelectorAll('.tab-btn').forEach(btn => btn.classList.remove('active'));
                document.querySelectorAll('.form-section').forEach(sect => sect.style.display = 'none');
                
                document.getElementById(`tab-${tab}`).classList.add('active');
                document.getElementById(`${tab}-section`).style.display = 'block';
                
                // Hide old results
                document.getElementById('results-grid').innerHTML = '';
                document.getElementById('results-header-container').style.display = 'none';
                document.getElementById('query-book-card').style.display = 'none';
                
                updateExplanation();
            }

            function applySuggestion(key, value) {
                const input = document.getElementById(`${key}-input`);
                input.value = value;
                
                // Programmatically trigger submit
                const form = input.closest('form');
                form.requestSubmit();
            }

            // Animate steps inside sidebar as progress occurs
            function animateLoaderSteps(tab, stepIndex) {
                const steps = document.querySelectorAll('.arch-step');
                steps.forEach((el, idx) => {
                    if (idx === stepIndex) {
                        el.classList.add('active');
                    } else {
                        el.classList.remove('active');
                    }
                });
            }

            async function handleFormSubmit(event, endpoint, key) {
                event.preventDefault();
                
                const inputVal = document.getElementById(`${key}-input`).value;
                const loader = document.getElementById('loader');
                const loaderStatus = document.getElementById('loader-status');
                const resultsHeader = document.getElementById('results-header-container');
                const resultsTitle = document.getElementById('results-title');
                const resultsMeta = document.getElementById('results-meta');
                const resultsGrid = document.getElementById('results-grid');
                const queryCard = document.getElementById('query-book-card');
                
                loader.style.display = 'flex';
                resultsGrid.innerHTML = '';
                resultsHeader.style.display = 'none';
                queryCard.style.display = 'none';
                
                // Visual progression simulator for loader
                const steps = currentTab === 'search' ? 
                    ['Retrieving raw query...', 'Running SentenceTransformer MiniLM embeddings...', 'Computing Cosine similarities against catalog...', 'Retrieving Top K nearest books...'] :
                    currentTab === 'personalized' ?
                    ['Retrieving User ID mapping...', 'Running Keras User Tower forward pass...', 'Querying local FAISS IndexFlatIP...', 'Retrieving matching personalized books...'] :
                    ['Retrieving catalog book index...', 'Extracting Book Tower embedding vectors...', 'Calculating distances on FAISS index...', 'Extracting nearest similar books...'];
                
                let step = 0;
                loaderStatus.innerText = steps[0];
                animateLoaderSteps(currentTab, 0);

                const statusInterval = setInterval(() => {
                    if (step < steps.length - 1) {
                        step++;
                        loaderStatus.innerText = steps[step];
                        animateLoaderSteps(currentTab, step);
                    }
                }, 400);

                // Prepare request payload
                const payload = { top_k: 12 };
                payload[key] = inputVal;
                
                try {
                    const response = await fetch(endpoint, {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify(payload)
                    });
                    
                    clearInterval(statusInterval);
                    
                    if (!response.ok) {
                        const err = await response.json();
                        throw new Error(err.detail || 'Failed to fetch recommendations');
                    }
                    
                    const data = await response.json();
                    loader.style.display = 'none';
                    resultsHeader.style.display = 'flex';
                    resultsTitle.innerText = getTitleText(data);
                    
                    if (data.results) {
                        resultsMeta.innerText = `${data.results.length} neural recommendations retrieved`;
                    }
                    
                    // Display query book if available (for similar books endpoint)
                    if (data.query_book) {
                        queryCard.style.display = 'flex';
                        queryCard.innerHTML = `
                            <img src="${data.query_book.image_url}" alt="Cover" onerror="this.src='https://images.unsplash.com/photo-1543002588-bfa74002ed7e?w=150'">
                            <div class="query-card-info">
                                <span style="color: var(--accent-primary); font-size: 0.85rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.05em;">Query Book Reference</span>
                                <h3 style="font-size: 1.4rem; margin-top: 5px; font-weight: 700; color: var(--text-bright);">${data.query_book.title}</h3>
                                <p style="color: var(--text-muted); margin-top: 2px; font-size: 0.95rem;">by ${data.query_book.authors}</p>
                                <div style="display: flex; gap: 10px; align-items: center; margin-top: 8px;">
                                    <span style="font-size: 0.8rem; background: rgba(129, 140, 248, 0.1); border: 1px solid rgba(129, 140, 248, 0.2); color: var(--accent-primary); padding: 2px 8px; border-radius: 4px;">ID: ${data.query_book.book_id}</span>
                                    <span style="font-size: 0.8rem; background: rgba(255,255,255,0.05); color: var(--text-muted); padding: 2px 8px; border-radius: 4px;">Genre: ${data.query_book.genre}</span>
                                </div>
                            </div>
                        `;
                    }
                    
                    // Display results
                    if (data.results && data.results.length > 0) {
                        data.results.forEach(book => {
                            const card = document.createElement('div');
                            card.className = 'book-card';
                            
                            // Check score rendering format
                            let scoreLabel = 'Score';
                            if (currentTab === 'search') {
                                scoreLabel = 'Cosine Sim';
                            } else if (currentTab === 'personalized') {
                                scoreLabel = 'Preference';
                            } else {
                                scoreLabel = 'Similarity';
                            }
                            
                            // If book cover image_url is empty, default to a beautiful Unsplash cover
                            const finalCover = book.image_url && book.image_url.trim() !== '' ? book.image_url : 'https://images.unsplash.com/photo-1543002588-bfa74002ed7e?w=300';
                            
                            card.innerHTML = `
                                <span class="badge">#${book.rank}</span>
                                <span class="score-badge">${scoreLabel}: ${book.score.toFixed(3)}</span>
                                <div class="book-cover-container">
                                    <img class="book-cover" src="${finalCover}" alt="Cover Image" onerror="this.src='https://images.unsplash.com/photo-1543002588-bfa74002ed7e?w=200'">
                                </div>
                                <h3 class="book-title" title="${book.title}">${book.title}</h3>
                                <p class="book-author">by ${book.authors}</p>
                                <div class="book-meta">
                                    <span class="category-badge">${book.genre}</span>
                                    <div class="rating-container">
                                        <span class="rating-star">★</span>
                                        <span>${book.average_rating.toFixed(2)}</span>
                                    </div>
                                </div>
                            `;
                            resultsGrid.appendChild(card);
                        });
                    } else {
                        resultsGrid.innerHTML = '<p style="text-align: center; grid-column: 1/-1; color: var(--text-muted); padding: 40px 0; font-size: 1.1rem;">No books found matching the recommendation query.</p>';
                    }
                    
                } catch (error) {
                    clearInterval(statusInterval);
                    loader.style.display = 'none';
                    alert('Error: ' + error.message);
                }
            }

            function getTitleText(data) {
                if (currentTab === 'search') {
                    return `Semantic matches for "${data.query}"`;
                } else if (currentTab === 'personalized') {
                    return `Personalized recommendations for User #${data.user_id} ${data.cold_start ? '(Cold-Start Fallback)' : ''}`;
                } else {
                    return `Books similar to "${data.query_book.title}"`;
                }
            }
        </script>
    </body>
    </html>
    """
    return html_content

