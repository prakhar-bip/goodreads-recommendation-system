import os
import pandas as pd
import numpy as np
import tensorflow as tf
import json
import torch
from tensorflow.keras import Model
from sentence_transformers import SentenceTransformer
import time

# Configuration of paths
PROCESSED_DATA_DIR = os.path.join("data", "processed")
MAPPINGS_DIR = os.path.join(PROCESSED_DATA_DIR, "mappings")
MODEL_PATH = os.path.join(PROCESSED_DATA_DIR, "two_tower_model.keras")
RAW_DATA_DIR = os.path.join("data", "raw")

def load_mapping(filename: str) -> dict:
    filepath = os.path.join(MAPPINGS_DIR, filename)
    with open(filepath, 'r') as f:
        return json.load(f)

def main() -> None:
    print("=== STARTING EMBEDDING GENERATION ===")
    
    # Check if trained model exists
    if not os.path.exists(MODEL_PATH):
        print(f"Error: Model not found at {MODEL_PATH}. Run training first.")
        return
        
    # Load model
    print(f"Loading trained Two-Tower model from: {MODEL_PATH}")
    model = tf.keras.models.load_model(MODEL_PATH)
    print("Model loaded successfully.")
    
    # Extract Book Tower sub-model
    print("Extracting Book Tower...")
    try:
        book_output = model.get_layer('book_final').output
        book_tower_inputs = model.inputs[1:]
        book_tower_model = Model(
            inputs=book_tower_inputs,
            outputs=book_output,
            name="BookTower"
        )
        print("Book Tower extracted successfully.")
    except Exception as e:
        print(f"Error extracting Book Tower: {e}")
        return
        
    # Load raw books and preprocess to get unique catalog
    print("\nLoading books catalog...")
    if not os.path.exists(os.path.join(RAW_DATA_DIR, "books.csv")):
        print("Error: books.csv raw file not found.")
        return
        
    books_df = pd.read_csv(os.path.join(RAW_DATA_DIR, "books.csv"))
    
    # We need to resolve genres for the books catalog just like we did in preprocess.py
    # Load tags for genre resolution
    print("Resolving genres for all books...")
    tags = pd.read_csv(os.path.join(RAW_DATA_DIR, "tags.csv"))
    book_tags = pd.read_csv(os.path.join(RAW_DATA_DIR, "book_tags.csv"))
    
    from src.data.preprocess import resolve_genres, GENRE_MAPPING
    books_processed = resolve_genres(books_df, book_tags, tags)
    books_processed['authors'] = books_processed['authors'].fillna("Unknown Author")
    
    # Load mappings
    user_map = load_mapping("user_mapping.json")
    book_map = load_mapping("book_mapping.json")
    author_map = load_mapping("author_mapping.json")
    genre_map = load_mapping("genre_mapping.json")
    
    # Helper to apply mappings
    def apply_map(val, mapping):
        if isinstance(val, (int, np.integer, np.int64)):
            key = str(int(val))
        elif isinstance(val, (float, np.floating, np.float64)):
            key = str(float(val))
        else:
            key = str(val)
        return mapping.get(key, mapping['<UNKNOWN>'])
        
    # Map all items
    print("Mapping catalog categories...")
    books_processed['mapped_book_id'] = books_processed['book_id'].apply(lambda x: apply_map(x, book_map))
    books_processed['mapped_author_id'] = books_processed['authors'].apply(lambda x: apply_map(x, author_map))
    books_processed['mapped_genre_id'] = books_processed['main_category'].apply(lambda x: apply_map(x, genre_map))
    
    # Load SentenceTransformer and vectorize titles for ALL books
    print("\nVectorizing titles for all books in catalog...")
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    sentence_model = SentenceTransformer('all-MiniLM-L6-v2', device=device)
    
    start_time = time.time()
    titles = books_processed['title'].fillna("Unknown Title").tolist()
    title_vectors = sentence_model.encode(titles, show_progress_bar=True, batch_size=128, convert_to_numpy=True)
    print(f"Vectorization complete in {time.time() - start_time:.2f}s")
    
    # Generate Book Embeddings
    print("\nRunning inference through Book Tower...")
    book_ids = books_processed['mapped_book_id'].values.astype('int32')
    author_ids = books_processed['mapped_author_id'].values.astype('int32')
    genre_ids = books_processed['mapped_genre_id'].values.astype('int32')
    title_vectors_input = title_vectors.astype('float32')
    
    start_time = time.time()
    book_embeddings = book_tower_model.predict(
        x=[book_ids, author_ids, genre_ids, title_vectors_input],
        batch_size=256
    )
    print(f"Generated embeddings of shape {book_embeddings.shape} in {time.time() - start_time:.2f}s")
    
    # Save files
    catalog_path = os.path.join(PROCESSED_DATA_DIR, "books_catalog.parquet")
    embeddings_path = os.path.join(PROCESSED_DATA_DIR, "book_embeddings.npy")
    
    # Store title vectors as a list in catalog df for reference if needed
    books_processed['title_vector'] = list(title_vectors)
    books_processed.to_parquet(catalog_path, index=False)
    np.save(embeddings_path, book_embeddings)
    
    print(f"Saved catalog metadata to {catalog_path}")
    print(f"Saved dense embeddings to {embeddings_path}")
    print("=== EMBEDDING GENERATION COMPLETE ===")

if __name__ == "__main__":
    main()
