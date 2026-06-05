import pytest
from fastapi.testclient import TestClient
import numpy as np
import pandas as pd
from unittest.mock import MagicMock

# Import the app and assets dictionary
from src.api.app import app, assets

@pytest.fixture(autouse=True)
def setup_mock_assets():
    """
    Fixtures that populate the global assets dict with mock objects
    so the API endpoints can be tested without loading real weights or indexing.
    """
    # 1. Create a dummy book catalog
    catalog_data = {
        'book_id': [101, 102, 103],
        'title': ['Mock Book One', 'Mock Book Two', 'Mock Book Three'],
        'authors': ['Author A', 'Author B', 'Author A'],
        'main_category': ['Fiction', 'Fantasy', 'Fiction'],
        'average_rating': [4.2, 4.5, 3.8],
        'image_url': ['http://cover1.jpg', 'http://cover2.jpg', 'http://cover3.jpg'],
        'title_vector': [list(np.random.randn(384)) for _ in range(3)]
    }
    books_catalog = pd.DataFrame(catalog_data)
    title_vectors = np.stack(books_catalog['title_vector'].values).astype('float32')
    
    # 2. Mock Book Embeddings
    book_embeddings = np.random.randn(3, 64).astype('float32')
    
    # 3. Mock FAISS index
    mock_index = MagicMock()
    # Let search return mock scores and indices
    mock_index.search.return_value = (np.array([0.9, 0.7]), np.array([1, 2]))
    
    # 4. Mock User Tower
    mock_user_tower = MagicMock()
    mock_user_tower.predict.return_value = np.random.randn(1, 64).astype('float32')
    
    # 5. Mock Sentence Transformer
    mock_sentence_model = MagicMock()
    mock_sentence_model.encode.return_value = np.random.randn(1, 384).astype('float32')
    
    # 6. Mock mappings
    user_mapping = {"200": 2, "300": 3, "<UNKNOWN>": 0}
    book_mapping = {"101": 2, "102": 3, "103": 4, "<UNKNOWN>": 0}
    book_id_to_index = {101: 0, 102: 1, 103: 2}
    
    # Populate assets
    assets['books_catalog'] = books_catalog
    assets['title_vectors'] = title_vectors
    assets['book_embeddings'] = book_embeddings
    assets['search_index'] = mock_index
    assets['user_tower_model'] = mock_user_tower
    assets['sentence_model'] = mock_sentence_model
    assets['user_mapping'] = user_mapping
    assets['book_mapping'] = book_mapping
    assets['book_id_to_index'] = book_id_to_index

def test_health_endpoint():
    """
    Verifies that the /health endpoint returns a 200 OK status.
    """
    client = TestClient(app)
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "healthy", "service": "Goodreads Recommender"}

def test_home_endpoint():
    """
    Verifies that the root / endpoint renders the HTML dashboard page.
    """
    client = TestClient(app)
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "Goodreads Recommender" in response.text

def test_search_endpoint():
    """
    Verifies the /api/search endpoint accepts valid payloads and queries correctly.
    """
    client = TestClient(app)
    payload = {"query": "adventure books", "top_k": 2}
    response = client.post("/api/search", json=payload)
    
    assert response.status_code == 200
    data = response.json()
    assert "query" in data
    assert "results" in data
    assert len(data["results"]) == 2
    # First item fields check
    first_result = data["results"][0]
    assert "title" in first_result
    assert "authors" in first_result
    assert "genre" in first_result
    assert "score" in first_result

def test_similar_endpoint():
    """
    Verifies the /api/recommend/similar endpoint returns top similarities.
    """
    client = TestClient(app)
    payload = {"book_id": 101, "top_k": 2}
    response = client.post("/api/recommend/similar", json=payload)
    
    assert response.status_code == 200
    data = response.json()
    assert "query_book" in data
    assert "results" in data
    assert len(data["results"]) <= 2

def test_personalized_endpoint():
    """
    Verifies the /api/recommend/personalized endpoint returns recommendations for warm and cold users.
    """
    client = TestClient(app)
    
    # Test warm user
    payload_warm = {"user_id": 200, "top_k": 2}
    response_warm = client.post("/api/recommend/personalized", json=payload_warm)
    assert response_warm.status_code == 200
    assert not response_warm.json()["cold_start"]
    
    # Test cold user (should map to <UNKNOWN> but still succeed)
    payload_cold = {"user_id": 9999, "top_k": 2}
    response_cold = client.post("/api/recommend/personalized", json=payload_cold)
    assert response_cold.status_code == 200
    assert response_cold.json()["cold_start"]
