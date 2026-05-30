import os
import numpy as np
import faiss

class BookSearchIndex:
    """
    In-memory FAISS Index wrapper for vector similarity search.
    Handles embedding normalization for cosine similarity.
    """
    def __init__(self, dimension: int = 64):
        self.dimension = dimension
        self.index = None
        
    def build_and_save(self, embeddings: np.ndarray, save_path: str) -> None:
        """
        L2-normalizes the input embeddings and builds a FAISS IndexFlatIP (Inner Product) index,
        then saves it to the specified path.
        """
        print(f"Building FAISS index with {embeddings.shape[0]} vectors...")
        
        # 1. Normalize embeddings for Cosine Similarity (Inner Product of normalized vectors)
        # Avoid division by zero by adding epsilon
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        normalized_embeddings = embeddings / (norms + 1e-10)
        
        # 2. Create the index
        self.index = faiss.IndexFlatIP(self.dimension)
        self.index.add(normalized_embeddings.astype('float32'))
        
        # 3. Save to disk
        faiss.write_index(self.index, save_path)
        print(f"FAISS index built and saved to {save_path}")
        
    def load(self, index_path: str) -> None:
        """
        Loads the FAISS index from disk.
        """
        if not os.path.exists(index_path):
            raise FileNotFoundError(f"FAISS index file not found at {index_path}")
        self.index = faiss.read_index(index_path)
        print(f"Successfully loaded FAISS index from {index_path} (Total vectors: {self.index.ntotal})")
        
    def search(self, query_vector: np.ndarray, top_k: int = 10) -> tuple:
        """
        Searches the index for the top K similar items.
        Returns: (scores, indices)
        """
        if self.index is None:
            raise ValueError("Index not loaded. Call load() first.")
            
        # Reshape query vector to (1, dim) if necessary
        query = query_vector.reshape(1, -1)
        
        # L2-normalize the query vector
        norm = np.linalg.norm(query, axis=1, keepdims=True)
        normalized_query = query / (norm + 1e-10)
        
        # Run FAISS search
        scores, indices = self.index.search(normalized_query.astype('float32'), top_k)
        
        # Return flat arrays for convenience
        return scores[0], indices[0]
