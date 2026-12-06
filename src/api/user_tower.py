import numpy as np


class NumpyUserTower:
    """
    Pure-NumPy inference implementation of the Keras User Tower sub-model.
    Produces identical 64-d user embeddings with minimal memory footprint.
    """

    def __init__(self, weights_path: str):
        data = np.load(weights_path)
        self.emb_weight = data["emb_weight"].astype(np.float32)
        self.dense1_kernel = data["dense1_kernel"].astype(np.float32)
        self.dense1_bias = data["dense1_bias"].astype(np.float32)
        self.bn_gamma = data["bn_gamma"].astype(np.float32)
        self.bn_beta = data["bn_beta"].astype(np.float32)
        self.bn_mean = data["bn_mean"].astype(np.float32)
        self.bn_var = data["bn_var"].astype(np.float32)
        self.bn_epsilon = float(data["bn_epsilon"])
        self.dense2_kernel = data["dense2_kernel"].astype(np.float32)
        self.dense2_bias = data["dense2_bias"].astype(np.float32)

    def predict(self, user_ids: np.ndarray, verbose: int = 0) -> np.ndarray:
        """
        Forward pass: Embedding -> Dense(128, relu) -> BatchNorm -> Dense(64, relu).
        """
        ids = np.asarray(user_ids, dtype=np.int64).reshape(-1)
        x = self.emb_weight[ids]
        x = np.maximum(0.0, x @ self.dense1_kernel + self.dense1_bias)
        x = (
            (x - self.bn_mean) / np.sqrt(self.bn_var + self.bn_epsilon)
        ) * self.bn_gamma + self.bn_beta
        x = np.maximum(0.0, x @ self.dense2_kernel + self.dense2_bias)
        return x.astype(np.float32)
