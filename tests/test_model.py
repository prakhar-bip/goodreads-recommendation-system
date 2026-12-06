import numpy as np
import tensorflow as tf
import pytest

from src.api.search import BookSearchIndex
from src.api.user_tower import NumpyUserTower
from src.models.export_serving import extract_user_tower_weights
from src.models.train import build_two_tower_model


def test_model_build_and_forward_pass():
    """
    Builds a Two-Tower model with small vocabulary size parameters
    and runs a mock forward pass to verify shapes and outputs.
    """
    num_users = 100
    num_books = 50
    num_authors = 30
    num_genres = 10
    embedding_dim = 16
    title_dim = 384

    model = build_two_tower_model(
        num_users=num_users,
        num_books=num_books,
        num_authors=num_authors,
        num_genres=num_genres,
        embedding_dim=embedding_dim,
        title_dim=title_dim,
    )

    assert len(model.inputs) == 5
    assert model.output_shape == (None, 1)

    batch_size = 4
    mock_inputs = {
        "user_input": np.random.randint(0, num_users, size=(batch_size, 1)).astype("int32"),
        "book_input": np.random.randint(0, num_books, size=(batch_size, 1)).astype("int32"),
        "author_input": np.random.randint(0, num_authors, size=(batch_size, 1)).astype("int32"),
        "genre_input": np.random.randint(0, num_genres, size=(batch_size, 1)).astype("int32"),
        "title_input": np.random.randn(batch_size, title_dim).astype("float32"),
    }

    outputs = model(mock_inputs, training=False)
    assert outputs.shape == (batch_size, 1)
    outputs_npy = outputs.numpy()
    assert np.all(outputs_npy >= 0.0)
    assert np.all(outputs_npy <= 1.0)


def test_numpy_user_tower_parity(tmp_path):
    """
    Verifies exported pure-NumPy User Tower weights produce numerically equivalent
    embeddings to the Keras User Tower sub-model.
    """
    model = build_two_tower_model(
        num_users=25, num_books=15, num_authors=10, num_genres=5, embedding_dim=64
    )
    weights_path = str(tmp_path / "user_tower_weights.npz")
    extract_user_tower_weights(model, weights_path)

    user_output = model.get_layer("user_final").output
    keras_user_tower = tf.keras.Model(inputs=model.inputs[0], outputs=user_output)
    numpy_user_tower = NumpyUserTower(weights_path)

    sample_ids = np.array([0, 1, 5, 12, 24], dtype=np.int32)
    keras_vecs = keras_user_tower.predict(sample_ids, verbose=0)
    numpy_vecs = numpy_user_tower.predict(sample_ids)

    assert numpy_vecs.shape == (5, 64)
    assert np.allclose(keras_vecs, numpy_vecs, atol=5e-3)


def test_faiss_search_index_retrieval():
    """
    Verifies BookSearchIndex normalizes vectors and retrieves exact nearest neighbor first.
    """
    embeddings = np.eye(5, 64, dtype="float32")
    index = BookSearchIndex(dimension=64)
    index.build(embeddings)

    scores, indices = index.search(embeddings[2], top_k=2)
    assert indices[0] == 2
    assert pytest.approx(scores[0], abs=1e-5) == 1.0
