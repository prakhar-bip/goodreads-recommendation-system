import numpy as np
import tensorflow as tf
import pytest
from src.models.train import build_two_tower_model

def test_model_build_and_forward_pass():
    """
    Builds a Two-Tower model with small vocabulary size parameters
    and runs a mock forward pass to verify shapes and outputs.
    """
    # Mock vocabulary sizes
    num_users = 100
    num_books = 50
    num_authors = 30
    num_genres = 10
    embedding_dim = 16
    title_dim = 384
    
    # Build model
    model = build_two_tower_model(
        num_users=num_users,
        num_books=num_books,
        num_authors=num_authors,
        num_genres=num_genres,
        embedding_dim=embedding_dim,
        title_dim=title_dim
    )
    
    # Verify input shapes
    assert len(model.inputs) == 5
    assert model.output_shape == (None, 1)
    
    # Generate mock inputs for a batch of 4 samples
    batch_size = 4
    mock_inputs = {
        "user_input": np.random.randint(0, num_users, size=(batch_size, 1)).astype('int32'),
        "book_input": np.random.randint(0, num_books, size=(batch_size, 1)).astype('int32'),
        "author_input": np.random.randint(0, num_authors, size=(batch_size, 1)).astype('int32'),
        "genre_input": np.random.randint(0, num_genres, size=(batch_size, 1)).astype('int32'),
        "title_input": np.random.randn(batch_size, title_dim).astype('float32')
    }
    
    # Run forward pass
    outputs = model(mock_inputs, training=False)
    
    # Verify outputs
    assert outputs.shape == (batch_size, 1)
    # Outputs should be probabilities between 0 and 1 due to Sigmoid
    outputs_npy = outputs.numpy()
    assert np.all(outputs_npy >= 0.0)
    assert np.all(outputs_npy <= 1.0)
