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
    Premium web interface dashboard (glassmorphic theme).
    """
    html_content = """
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>Goodreads Book Recommender - Two-Tower Neural Network</title>
        <!-- Outfit Modern Typography -->
        <link href="https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;800&display=swap" rel="stylesheet">
        <style>
            :root {
                --bg-gradient: linear-gradient(135deg, #0f172a 0%, #1e1b4b 100%);
                --glass-bg: rgba(255, 255, 255, 0.03);
                --glass-border: rgba(255, 255, 255, 0.08);
                --accent-primary: #818cf8;
                --accent-glow: rgba(129, 140, 248, 0.3);
                --text-main: #f8fafc;
                --text-muted: #94a3b8;
                --card-hover: rgba(255, 255, 255, 0.06);
            }

            * {
                box-sizing: border-box;
                margin: 0;
                padding: 0;
                font-family: 'Outfit', sans-serif;
            }

            body {
                background: var(--bg-gradient);
                color: var(--text-main);
                min-height: 100vh;
                padding: 40px 20px;
                display: flex;
                flex-direction: column;
                align-items: center;
                overflow-x: hidden;
            }

            .container {
                width: 100%;
                max-width: 1200px;
            }

            header {
                text-align: center;
                margin-bottom: 40px;
            }

            header h1 {
                font-size: 3rem;
                font-weight: 800;
                background: linear-gradient(to right, #c7d2fe, #818cf8, #a78bfa);
                -webkit-background-clip: text;
                -webkit-text-fill-color: transparent;
                margin-bottom: 10px;
                letter-spacing: -0.05em;
            }

            header p {
                font-size: 1.1rem;
                color: var(--text-muted);
                font-weight: 300;
            }

            /* Glassmorphism Controls Section */
            .controls-panel {
                background: var(--glass-bg);
                border: 1px solid var(--glass-border);
                backdrop-filter: blur(16px);
                border-radius: 20px;
                padding: 30px;
                margin-bottom: 40px;
                box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.37);
            }

            /* Tab Navigation */
            .tabs {
                display: flex;
                gap: 15px;
                margin-bottom: 25px;
                border-bottom: 1px solid var(--glass-border);
                padding-bottom: 15px;
            }

            .tab-btn {
                background: transparent;
                border: none;
                color: var(--text-muted);
                font-size: 1.1rem;
                font-weight: 600;
                cursor: pointer;
                padding: 8px 16px;
                border-radius: 8px;
                transition: all 0.3s ease;
            }

            .tab-btn.active {
                color: var(--accent-primary);
                background: rgba(129, 140, 248, 0.1);
                box-shadow: 0 0 15px var(--accent-glow);
            }

            /* Forms styling */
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
                background: rgba(0, 0, 0, 0.2);
                border: 1px solid var(--glass-border);
                padding: 16px 20px;
                border-radius: 12px;
                color: var(--text-main);
                font-size: 1.1rem;
                outline: none;
                transition: all 0.3s ease;
            }

            input:focus {
                border-color: var(--accent-primary);
                box-shadow: 0 0 15px var(--accent-glow);
            }

            button.submit-btn {
                background: var(--accent-primary);
                color: #0f172a;
                font-weight: 600;
                font-size: 1.1rem;
                border: none;
                padding: 0 30px;
                border-radius: 12px;
                cursor: pointer;
                transition: all 0.3s ease;
                box-shadow: 0 4px 15px var(--accent-glow);
            }

            button.submit-btn:hover {
                transform: translateY(-2px);
                box-shadow: 0 6px 20px var(--accent-glow);
                filter: brightness(1.1);
            }

            /* Results Section */
            .results-title {
                font-size: 1.5rem;
                margin-bottom: 20px;
                font-weight: 600;
                display: none;
                color: #c7d2fe;
            }

            .query-card {
                background: rgba(129, 140, 248, 0.05);
                border: 1px solid rgba(129, 140, 248, 0.2);
                border-radius: 12px;
                padding: 20px;
                margin-bottom: 25px;
                display: none;
                align-items: center;
                gap: 20px;
            }

            .query-card img {
                height: 80px;
                border-radius: 6px;
                box-shadow: 0 4px 10px rgba(0,0,0,0.3);
            }

            .results-grid {
                display: grid;
                grid-template-columns: repeat(auto-fill, minmax(280px, 1fr));
                gap: 25px;
                width: 100%;
            }

            /* Book Cards */
            .book-card {
                background: var(--glass-bg);
                border: 1px solid var(--glass-border);
                border-radius: 16px;
                padding: 20px;
                display: flex;
                flex-direction: column;
                align-items: center;
                text-align: center;
                transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
                position: relative;
                overflow: hidden;
            }

            .book-card:hover {
                transform: translateY(-8px);
                background: var(--card-hover);
                border-color: rgba(255, 255, 255, 0.15);
                box-shadow: 0 12px 30px rgba(0, 0, 0, 0.4);
            }

            .badge {
                position: absolute;
                top: 15px;
                left: 15px;
                background: rgba(129, 140, 248, 0.2);
                border: 1px solid var(--accent-primary);
                color: var(--text-main);
                padding: 4px 8px;
                border-radius: 20px;
                font-size: 0.8rem;
                font-weight: 600;
            }

            .score-badge {
                position: absolute;
                top: 15px;
                right: 15px;
                background: rgba(16, 185, 129, 0.1);
                border: 1px solid #10b981;
                color: #34d399;
                padding: 4px 8px;
                border-radius: 20px;
                font-size: 0.8rem;
                font-weight: 600;
            }

            .book-cover {
                width: 120px;
                height: 180px;
                object-fit: cover;
                border-radius: 8px;
                margin-top: 15px;
                margin-bottom: 20px;
                box-shadow: 0 8px 24px rgba(0, 0, 0, 0.5);
                transition: transform 0.3s ease;
            }

            .book-card:hover .book-cover {
                transform: scale(1.05);
            }

            .book-title {
                font-size: 1.1rem;
                font-weight: 600;
                margin-bottom: 8px;
                color: var(--text-main);
                line-height: 1.3;
                height: 2.6em;
                display: -webkit-box;
                -webkit-line-clamp: 2;
                -webkit-box-orient: vertical;
                overflow: hidden;
            }

            .book-author {
                font-size: 0.9rem;
                color: var(--text-muted);
                margin-bottom: 12px;
                font-weight: 300;
                white-space: nowrap;
                overflow: hidden;
                text-overflow: ellipsis;
                width: 100%;
            }

            .book-meta {
                display: flex;
                justify-content: space-between;
                width: 100%;
                font-size: 0.85rem;
                border-top: 1px solid var(--glass-border);
                padding-top: 12px;
                margin-top: auto;
                color: var(--text-muted);
            }

            .rating-star {
                color: #fbbf24;
                margin-right: 4px;
            }

            /* Loading Spinner */
            .loader {
                display: none;
                justify-content: center;
                align-items: center;
                margin: 40px 0;
            }

            .spinner {
                width: 50px;
                height: 50px;
                border: 5px solid rgba(255, 255, 255, 0.1);
                border-top-color: var(--accent-primary);
                border-radius: 50%;
                animation: spin 1s linear infinite;
                box-shadow: 0 0 15px var(--accent-glow);
            }

            @keyframes spin {
                to { transform: rotate(360deg); }
            }

            @media (max-width: 768px) {
                .search-form {
                    flex-direction: column;
                }
                button.submit-btn {
                    padding: 16px 0;
                }
            }
        </style>
    </head>
    <body>
        <div class="container">
            <header>
                <h1>Goodreads Recommender</h1>
                <p>Interactive Two-Tower Neural Network Recommendation Engine & FAISS Vector Search</p>
            </header>

            <div class="controls-panel">
                <div class="tabs">
                    <button class="tab-btn active" onclick="switchTab('search')">Semantic Search</button>
                    <button class="tab-btn" onclick="switchTab('personalized')">Personalized Recommendation</button>
                    <button class="tab-btn" onclick="switchTab('similar')">Similar Books (Item-Item)</button>
                </div>

                <!-- Semantic Search Form -->
                <div id="search-section" class="form-section">
                    <form onsubmit="handleFormSubmit(event, '/api/search', 'query')" class="search-form">
                        <div class="input-group">
                            <input type="text" id="query-input" placeholder="Search for books by concept (e.g. 'magic schools and wizards', 'gritty cyberpunk detective')..." required>
                        </div>
                        <button type="submit" class="submit-btn">Search</button>
                    </form>
                </div>

                <!-- Personalized Recommendation Form -->
                <div id="personalized-section" class="form-section" style="display: none;">
                    <form onsubmit="handleFormSubmit(event, '/api/recommend/personalized', 'user_id')" class="search-form">
                        <div class="input-group">
                            <input type="number" id="user_id-input" placeholder="Enter User ID (e.g., 200, 3120, 4820)..." required>
                        </div>
                        <button type="submit" class="submit-btn">Get Recommendations</button>
                    </form>
                </div>

                <!-- Similar Books Form -->
                <div id="similar-section" class="form-section" style="display: none;">
                    <form onsubmit="handleFormSubmit(event, '/api/recommend/similar', 'book_id')" class="search-form">
                        <div class="input-group">
                            <input type="number" id="book_id-input" placeholder="Enter Goodreads Book ID (e.g., 1 for Harry Potter, 2 for Hobbit)..." required>
                        </div>
                        <button type="submit" class="submit-btn">Find Similar</button>
                    </form>
                </div>
            </div>

            <!-- Loader -->
            <div class="loader" id="loader">
                <div class="spinner"></div>
            </div>

            <!-- Results Card -->
            <div class="query-card" id="query-book-card">
                <!-- Dynamically filled on similar book search -->
            </div>

            <!-- Results -->
            <h2 class="results-title" id="results-title">Recommendations</h2>
            <div class="results-grid" id="results-grid">
                <!-- Dynamically filled with book cards -->
            </div>
        </div>

        <script>
            let currentTab = 'search';

            function switchTab(tab) {
                currentTab = tab;
                document.querySelectorAll('.tab-btn').forEach(btn => btn.classList.remove('active'));
                document.querySelectorAll('.form-section').forEach(sect => sect.style.display = 'none');
                
                event.target.classList.add('active');
                document.getElementById(`${tab}-section`).style.display = 'block';
                
                // Hide old results
                document.getElementById('results-grid').innerHTML = '';
                document.getElementById('results-title').style.display = 'none';
                document.getElementById('query-book-card').style.display = 'none';
            }

            async function handleFormSubmit(event, endpoint, key) {
                event.preventDefault();
                
                const inputVal = document.getElementById(`${key}-input`).value;
                const loader = document.getElementById('loader');
                const resultsTitle = document.getElementById('results-title');
                const resultsGrid = document.getElementById('results-grid');
                const queryCard = document.getElementById('query-book-card');
                
                loader.style.display = 'flex';
                resultsGrid.innerHTML = '';
                resultsTitle.style.display = 'none';
                queryCard.style.display = 'none';
                
                // Prepare request payload
                const payload = { top_k: 12 };
                payload[key] = inputVal;
                
                try {
                    const response = await fetch(endpoint, {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify(payload)
                    });
                    
                    if (!response.ok) {
                        const err = await response.json();
                        throw new Error(err.detail || 'Failed to fetch recommendations');
                    }
                    
                    const data = await response.json();
                    loader.style.display = 'none';
                    resultsTitle.style.display = 'block';
                    resultsTitle.innerText = getTitleText(data);
                    
                    // Display query book if available (for similar books endpoint)
                    if (data.query_book) {
                        queryCard.style.display = 'flex';
                        queryCard.innerHTML = `
                            <img src="${data.query_book.image_url}" alt="Cover" onerror="this.src='https://images.unsplash.com/photo-1543002588-bfa74002ed7e?w=150'">
                            <div>
                                <span style="color: var(--accent-primary); font-size: 0.9rem; font-weight: 600;">Selected Book Reference</span>
                                <h3 style="font-size: 1.3rem; margin-top: 5px;">${data.query_book.title}</h3>
                                <p style="color: var(--text-muted); margin-top: 2px;">by ${data.query_book.authors}</p>
                                <p style="font-size: 0.9rem; color: var(--accent-primary); margin-top: 5px;">Genre: ${data.query_book.genre}</p>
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
                            let scoreColor = '#34d399';
                            if (currentTab === 'search') {
                                scoreLabel = 'Similarity';
                            }
                            
                            card.innerHTML = `
                                <span class="badge">#${book.rank}</span>
                                <span class="score-badge">${scoreLabel}: ${book.score.toFixed(3)}</span>
                                <img class="book-cover" src="${book.image_url}" alt="Book Cover" onerror="this.src='https://images.unsplash.com/photo-1543002588-bfa74002ed7e?w=150'">
                                <h3 class="book-title" title="${book.title}">${book.title}</h3>
                                <p class="book-author">by ${book.authors}</p>
                                <div class="book-meta">
                                    <span>${book.genre}</span>
                                    <span><span class="rating-star">★</span>${book.average_rating.toFixed(2)}</span>
                                </div>
                            `;
                            resultsGrid.appendChild(card);
                        });
                    } else {
                        resultsGrid.innerHTML = '<p style="text-align: center; grid-column: 1/-1; color: var(--text-muted);">No recommendations found.</p>';
                    }
                    
                } catch (error) {
                    loader.style.display = 'none';
                    alert(error.message);
                }
            }

            function getTitleText(data) {
                if (currentTab === 'search') {
                    return `Semantic Search Results for "${data.query}"`;
                } else if (currentTab === 'personalized') {
                    return `Personalized Recommendations for User ${data.user_id} ${data.cold_start ? '(Cold Start Fallback)' : ''}`;
                } else {
                    return `Books Similar to "${data.query_book.title}"`;
                }
            }
        </script>
    </body>
    </html>
    """
    return html_content
