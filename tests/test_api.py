from unittest.mock import MagicMock
from fastapi.testclient import TestClient
import numpy as np
import pandas as pd
import pytest

from src.api.app import app, assets


@pytest.fixture(autouse=True)
def setup_mock_assets():
    """
    Populates global assets with mock objects so API endpoints can be tested
    without requiring disk weights on CI runners.
    """
    assets.clear()
    catalog_data = {
        "book_id": [101, 102, 103],
        "title": ["Mock Book One", "Wizard Academy", "Mock Book Three"],
        "authors": ["Author A", "Author B", "Author A"],
        "main_category": ["Fiction", "Fantasy", "Fiction"],
        "average_rating": [4.2, np.nan, 3.8],
        "image_url": ["http://cover1.jpg", None, "http://cover3.jpg"],
        "title_vector": [list(np.random.randn(384)) for _ in range(3)],
    }
    books_catalog = pd.DataFrame(catalog_data)
    title_vectors = np.stack(books_catalog["title_vector"].values).astype("float32")
    book_embeddings = np.random.randn(3, 64).astype("float32")

    mock_index = MagicMock()
    mock_index.search.return_value = (np.array([0.9, 0.7]), np.array([1, 2]))

    mock_user_tower = MagicMock()
    mock_user_tower.predict.return_value = np.random.randn(1, 64).astype("float32")

    mock_sentence_model = MagicMock()
    mock_sentence_model.encode.return_value = np.random.randn(1, 384).astype("float32")

    user_mapping = {"200": 2, "300": 3, "<UNKNOWN>": 0, "<MISSING>": 1}
    book_mapping = {"101": 2, "102": 3, "103": 4, "<UNKNOWN>": 0, "<MISSING>": 1}
    book_id_to_index = {101: 0, 102: 1, 103: 2}

    assets["books_catalog"] = books_catalog
    assets["title_vectors"] = title_vectors
    assets["book_embeddings"] = book_embeddings
    assets["search_index"] = mock_index
    assets["user_tower_model"] = mock_user_tower
    assets["sentence_model"] = mock_sentence_model
    assets["user_mapping"] = user_mapping
    assets["book_mapping"] = book_mapping
    assets["book_id_to_index"] = book_id_to_index
    assets["sample_users"] = [{"user_id": 200, "badge": "Active", "is_cold": False, "description": "Test", "history": "Mock"}]
    assets["model_metrics"] = {"catalog_books": 3, "hit_rate_at_10": 26.8, "mrr": 0.1276}
    assets["backend"] = "mock-backend"
    assets["started_at"] = 0.0


def test_health_endpoint():
    client = TestClient(app)
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert data["service"] == "Goodreads Recommender"
    assert data["books_indexed"] == 3


def test_home_endpoint():
    client = TestClient(app)
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "Goodreads Book Recommender" in response.text


def test_stats_and_samples_endpoints():
    client = TestClient(app)
    stats_res = client.get("/api/stats")
    assert stats_res.status_code == 200
    assert "Fantasy" in stats_res.json()["genres"]

    samples_res = client.get("/api/samples")
    assert samples_res.status_code == 200
    assert len(samples_res.json()["users"]) == 1
    assert len(samples_res.json()["books"]) == 3


def test_catalog_books_search_and_nan_safety():
    client = TestClient(app)
    res = client.get("/api/books?q=Wizard")
    assert res.status_code == 200
    items = res.json()["results"]
    assert len(items) == 1
    assert items[0]["title"] == "Wizard Academy"
    assert items[0]["average_rating"] == 0.0
    assert items[0]["image_url"] == ""


def test_search_endpoint_and_genre_filter():
    client = TestClient(app)
    response = client.post("/api/search", json={"query": "adventure books", "top_k": 2})
    assert response.status_code == 200
    data = response.json()
    assert data["query"] == "adventure books"
    assert "latency_ms" in data
    assert len(data["results"]) == 2

    filtered = client.post(
        "/api/search", json={"query": "magic", "top_k": 2, "genre": "Fantasy"}
    )
    assert filtered.status_code == 200
    assert all(r["genre"] == "Fantasy" for r in filtered.json()["results"])


def test_similar_endpoint():
    client = TestClient(app)
    response = client.post("/api/recommend/similar", json={"book_id": 101, "top_k": 2})
    assert response.status_code == 200
    data = response.json()
    assert "query_book" in data
    assert "latency_ms" in data
    assert len(data["results"]) <= 2

    missing = client.post("/api/recommend/similar", json={"book_id": 99999, "top_k": 2})
    assert missing.status_code == 404


def test_personalized_endpoint():
    client = TestClient(app)
    response_warm = client.post("/api/recommend/personalized", json={"user_id": 200, "top_k": 2})
    assert response_warm.status_code == 200
    assert not response_warm.json()["cold_start"]

    response_cold = client.post("/api/recommend/personalized", json={"user_id": 9999, "top_k": 2})
    assert response_cold.status_code == 200
    assert response_cold.json()["cold_start"]
