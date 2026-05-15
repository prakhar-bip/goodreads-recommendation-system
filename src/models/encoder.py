import os
import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
import torch
import time

# Configuration of paths
PROCESSED_DATA_DIR = os.path.join("data", "processed")

def encode_titles(df: pd.DataFrame, model: SentenceTransformer, batch_size: int = 128) -> list:
    """
    Encodes book titles into dense vectors.
    """
    print(f"Encoding {len(df):,} book titles...")
    titles = df['title'].fillna("Unknown Title").tolist()
    
    start_time = time.time()
    # Generate embeddings
    vectors = model.encode(
        titles,
        show_progress_bar=True,
        batch_size=batch_size,
        convert_to_numpy=True
    )
    elapsed = time.time() - start_time
    print(f"Generated {vectors.shape[0]:,} vectors of dimension {vectors.shape[1]} in {elapsed:.2f}s")
    return list(vectors)

def main() -> None:
    """
    Main vectorization routine.
    """
    print("=== STARTING TITLE VECTORIZATION ===")
    
    # Check if GPU is available
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    # Check if processed files exist
    splits = ['train', 'val', 'test']
    for split in splits:
        path = os.path.join(PROCESSED_DATA_DIR, f"{split}.parquet")
        if not os.path.exists(path):
            print(f"Error: Processed split file {path} not found. Run preprocessing first.")
            return
            
    # Load SentenceTransformer model
    print("Loading SentenceTransformer model 'all-MiniLM-L6-v2'...")
    model = SentenceTransformer('all-MiniLM-L6-v2', device=device)
    print("Model loaded successfully.")
    
    # Load all splits to find unique titles
    print("Loading all splits to find unique titles...")
    dfs = {}
    all_titles = set()
    for split in splits:
        path = os.path.join(PROCESSED_DATA_DIR, f"{split}.parquet")
        df = pd.read_parquet(path)
        dfs[split] = df
        all_titles.update(df['title'].fillna("Unknown Title").unique())
        
    all_titles_list = list(all_titles)
    print(f"Found {len(all_titles_list):,} unique book titles across all splits.")
    
    # Encode unique titles
    print("Encoding unique titles...")
    start_time = time.time()
    vectors = model.encode(
        all_titles_list,
        show_progress_bar=True,
        batch_size=128,
        convert_to_numpy=True
    )
    print(f"Generated vectors of shape {vectors.shape} in {time.time() - start_time:.2f}s")
    
    # Create title to vector mapping
    title_to_vector = {title: vec for title, vec in zip(all_titles_list, list(vectors))}
    
    # Map and save splits
    for split in splits:
        df = dfs[split]
        print(f"Mapping title vectors for {split} set...")
        df['title_vector'] = df['title'].fillna("Unknown Title").map(title_to_vector)
        
        # Save updated split
        dest_path = os.path.join(PROCESSED_DATA_DIR, f"{split}_vectorized.parquet")
        df.to_parquet(dest_path, index=False)
        print(f"Saved vectorized split to {dest_path}")
        
    print("\n=== TITLE VECTORIZATION COMPLETE ===")

if __name__ == "__main__":
    main()
