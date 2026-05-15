import os
import pandas as pd
import numpy as np
import tensorflow as tf
import json
import random
from tensorflow.keras import Model

# Configuration of paths
PROCESSED_DATA_DIR = os.path.join("data", "processed")
MAPPINGS_DIR = os.path.join(PROCESSED_DATA_DIR, "mappings")
MODEL_PATH = os.path.join(PROCESSED_DATA_DIR, "two_tower_model.keras")

def main() -> None:
    print("=== STARTING MODEL EVALUATION ===")
    
    # Check dependencies
    if not os.path.exists(MODEL_PATH):
        print(f"Error: Model not found at {MODEL_PATH}. Run training first.")
        return
        
    catalog_path = os.path.join(PROCESSED_DATA_DIR, "books_catalog.parquet")
    embeddings_path = os.path.join(PROCESSED_DATA_DIR, "book_embeddings.npy")
    test_path = os.path.join(PROCESSED_DATA_DIR, "test_vectorized.parquet")
    
    if not os.path.exists(catalog_path) or not os.path.exists(embeddings_path):
        print("Error: Books catalog or embeddings not found. Run generate_embeddings.py first.")
        return
        
    if not os.path.exists(test_path):
        print("Error: Vectorized test set not found. Run vectorization first.")
        return
        
    # Load data
    print("Loading test data and embeddings...")
    test_df = pd.read_parquet(test_path)
    books_catalog = pd.read_parquet(catalog_path)
    book_embeddings = np.load(embeddings_path)
    
    # Load mappings
    with open(os.path.join(MAPPINGS_DIR, "book_mapping.json"), 'r') as f:
        book_map = json.load(f)
        
    print(f"Loaded test set with {len(test_df):,} rows")
    print(f"Loaded books catalog with {len(books_catalog):,} items")
    print(f"Book embeddings shape: {book_embeddings.shape}")
    
    # Map mapped_book_id to its index in the books_catalog/embeddings array
    # This is critical to retrieve the correct book embedding
    book_id_to_index = pd.Series(books_catalog.index, index=books_catalog['mapped_book_id']).to_dict()
    
    # Load model and extract User Tower
    print("Loading Two-Tower model...")
    model = tf.keras.models.load_model(MODEL_PATH)
    
    try:
        user_output = model.get_layer('user_final').output
        user_input = model.inputs[0]
        user_tower_model = Model(inputs=user_input, outputs=user_output, name="UserTower")
        print("User Tower sub-model extracted successfully.")
    except Exception as e:
        print(f"Error extracting User Tower: {e}")
        return
        
    # Evaluation configuration
    TOP_K = 10
    NUM_NEGATIVES = 50
    NUM_EVAL_SAMPLES = min(500, len(test_df))  # Evaluate on up to 500 samples for speed
    
    print(f"\nEvaluation settings:")
    print(f"  Evaluation samples: {NUM_EVAL_SAMPLES}")
    print(f"  Negative samples per positive: {NUM_NEGATIVES}")
    print(f"  Hit Rate @ K: {TOP_K}")
    
    # Get all valid mapped book IDs for negative sampling
    all_mapped_book_ids = list(book_id_to_index.keys())
    
    hits = 0
    reciprocal_ranks = []
    evaluated_count = 0
    
    # Sample subset of test interactions
    eval_df = test_df.sample(n=NUM_EVAL_SAMPLES, random_state=42).reset_index(drop=True)
    
    print("\nEvaluating...")
    
    # Pre-generate user vectors for all eval samples in a batch for speed
    user_inputs = eval_df['mapped_user_id'].values.astype('int32')
    user_vectors = user_tower_model.predict(user_inputs, batch_size=128)
    
    for i in range(len(eval_df)):
        row = eval_df.iloc[i]
        user_vec = user_vectors[i].reshape(1, -1)
        
        pos_book_id = int(row['mapped_book_id'])
        if pos_book_id not in book_id_to_index:
            continue  # Skip if positive book not in mapping
            
        pos_idx = book_id_to_index[pos_book_id]
        pos_emb = book_embeddings[pos_idx].reshape(1, -1)
        
        # Select negative samples
        neg_indices = []
        while len(neg_indices) < NUM_NEGATIVES:
            random_id = random.choice(all_mapped_book_ids)
            if random_id != pos_book_id:
                neg_indices.append(book_id_to_index[random_id])
                
        # Get negative embeddings
        neg_embs = book_embeddings[neg_indices]  # Shape: (NUM_NEGATIVES, 64)
        
        # Calculate similarity scores (dot product)
        pos_score = np.dot(user_vec, pos_emb.T).item()
        neg_scores = np.dot(user_vec, neg_embs.T).flatten()
        
        # Combine scores and rank
        all_scores = np.append(neg_scores, pos_score)
        # Sort in descending order
        sorted_indices = np.argsort(all_scores)[::-1]
        
        # Find index of the positive item in sorted list (positive score is at index NUM_NEGATIVES of all_scores)
        rank = np.where(sorted_indices == NUM_NEGATIVES)[0][0] + 1
        
        # Calculate metrics
        if rank <= TOP_K:
            hits += 1
        reciprocal_ranks.append(1.0 / rank)
        evaluated_count += 1
        
    # Output metrics
    hit_rate = hits / evaluated_count if evaluated_count > 0 else 0
    mrr = np.mean(reciprocal_ranks) if evaluated_count > 0 else 0
    
    print("\n=== EVALUATION METRICS ===")
    print(f"Total Evaluated Interactions: {evaluated_count}")
    print(f"Hit Rate @ 10: {hit_rate:.4%}")
    print(f"Mean Reciprocal Rank (MRR): {mrr:.4f}")
    print("==========================")
    
    # Save evaluation report
    report_dir = os.path.join("results")
    os.makedirs(report_dir, exist_ok=True)
    report_path = os.path.join(report_dir, "evaluation_report.txt")
    with open(report_path, 'w') as f:
        f.write("=== TWO-TOWER RECOMMENDATION MODEL EVALUATION REPORT ===\n")
        f.write(f"Timestamp: {pd.Timestamp.now()}\n")
        f.write(f"Total Evaluated Interactions: {evaluated_count}\n")
        f.write(f"Hit Rate @ 10: {hit_rate:.4%}\n")
        f.write(f"Mean Reciprocal Rank (MRR): {mrr:.4f}\n")
        
    print(f"Saved report to {report_path}")
    print("=== MODEL EVALUATION COMPLETE ===")

if __name__ == "__main__":
    main()
