import os
import numpy as np
import faiss


class BookSearchIndex:
    """
    In-memory FAISS Index wrapper for vector similarity search.
    Handles L2 embedding normalization for cosine similarity via IndexFlatIP.
    """

    def __init__(self, dimension: int = 64):
        self.dimension = dimension
        self.index = None

    @staticmethod
    def _normalize(embeddings: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        return (embeddings / (norms + 1e-10)).astype("float32")

    def build(self, embeddings: np.ndarray) -> None:
        """
        L2-normalizes input embeddings and builds an in-memory FAISS IndexFlatIP.
        """
        normalized = self._normalize(embeddings)
        self.index = faiss.IndexFlatIP(self.dimension)
        self.index.add(normalized)

    def build_and_save(self, embeddings: np.ndarray, save_path: str) -> None:
        """
        Builds a FAISS IndexFlatIP index and saves it to disk.
        """
        print(f"Building FAISS index with {embeddings.shape[0]} vectors...")
        self.build(embeddings)
        faiss.write_index(self.index, save_path)
        print(f"FAISS index built and saved to {save_path}")

    def load(self, index_path: str) -> None:
        """
        Loads the FAISS index from disk.
        """
        if not os.path.exists(index_path):
            raise FileNotFoundError(f"FAISS index file not found at {index_path}")
        self.index = faiss.read_index(index_path)
        print(
            f"Successfully loaded FAISS index from {index_path} "
            f"(Total vectors: {self.index.ntotal})"
        )

    def search(self, query_vector: np.ndarray, top_k: int = 10) -> tuple:
        """
        Searches the index for the top K similar items.
        Returns: (scores, indices)
        """
        if self.index is None:
            raise ValueError("Index not loaded. Call load() or build() first.")

        query = np.asarray(query_vector, dtype="float32").reshape(1, -1)
        normalized_query = self._normalize(query)
        scores, indices = self.index.search(normalized_query, top_k)
        return scores[0], indices[0]
