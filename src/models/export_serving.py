import json
import os
import re
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import Model

from src.api.search import BookSearchIndex
from src.api.user_tower import NumpyUserTower

PROCESSED_DATA_DIR = os.path.join("data", "processed")
MAPPINGS_DIR = os.path.join(PROCESSED_DATA_DIR, "mappings")
MODEL_PATH = os.path.join(PROCESSED_DATA_DIR, "two_tower_model.keras")
CATALOG_PATH = os.path.join(PROCESSED_DATA_DIR, "books_catalog.parquet")
EMBEDDINGS_PATH = os.path.join(PROCESSED_DATA_DIR, "book_embeddings.npy")
TRAIN_PARQUET_PATH = os.path.join(PROCESSED_DATA_DIR, "train.parquet")
EVAL_REPORT_PATH = os.path.join("results", "evaluation_report.txt")

ARTIFACTS_DIR = "artifacts"
ARTIFACTS_MAPPINGS_DIR = os.path.join(ARTIFACTS_DIR, "mappings")


def extract_user_tower_weights(two_tower_model: tf.keras.Model, save_path: str) -> None:
    """
    Extracts User Tower weights into a compact compressed NPZ file for pure-NumPy serving.
    """
    user_output = two_tower_model.get_layer("user_final").output
    user_input = two_tower_model.inputs[0]
    user_tower = Model(inputs=user_input, outputs=user_output, name="UserTower")

    emb_layer = two_tower_model.get_layer("user_emb_layer")
    emb_weight = emb_layer.get_weights()[0].astype(np.float16)

    dense_layers = [
        layer
        for layer in user_tower.layers
        if isinstance(layer, tf.keras.layers.Dense)
    ]
    bn_layers = [
        layer
        for layer in user_tower.layers
        if isinstance(layer, tf.keras.layers.BatchNormalization)
    ]

    if len(dense_layers) != 2 or len(bn_layers) != 1:
        raise ValueError(
            f"Unexpected User Tower architecture: {len(dense_layers)} Dense, {len(bn_layers)} BN layers."
        )

    dense1_kernel, dense1_bias = dense_layers[0].get_weights()
    dense2_kernel, dense2_bias = dense_layers[1].get_weights()
    bn_gamma, bn_beta, bn_mean, bn_var = bn_layers[0].get_weights()
    bn_epsilon = np.array(bn_layers[0].epsilon, dtype=np.float32)

    np.savez_compressed(
        save_path,
        emb_weight=emb_weight,
        dense1_kernel=dense1_kernel.astype(np.float32),
        dense1_bias=dense1_bias.astype(np.float32),
        bn_gamma=bn_gamma.astype(np.float32),
        bn_beta=bn_beta.astype(np.float32),
        bn_mean=bn_mean.astype(np.float32),
        bn_var=bn_var.astype(np.float32),
        bn_epsilon=bn_epsilon,
        dense2_kernel=dense2_kernel.astype(np.float32),
        dense2_bias=dense2_bias.astype(np.float32),
    )
    print(f"Exported User Tower weights to {save_path}")


def build_sample_users(user_mapping: dict) -> list[dict]:
    """
    Selects 3 diverse, verified active users from train.parquet so the live UI
    displays real user histories rather than stale hardcoded IDs.
    """
    if not os.path.exists(TRAIN_PARQUET_PATH):
        return []

    train_df = pd.read_parquet(TRAIN_PARQUET_PATH)
    pos_df = train_df[train_df["positive"] == 1].copy()

    # Find users with at least 8 positive ratings across training interactions
    user_counts = pos_df["user_id"].value_counts()
    active_users = user_counts[user_counts >= 8].index.tolist()

    selected = []
    seen_top_genres = set()
    for uid in active_users:
        if str(uid) not in user_mapping:
            continue
        user_rows = pos_df[pos_df["user_id"] == uid]
        top_genres = user_rows["main_category"].value_counts().head(2).index.tolist()
        primary_genre = top_genres[0] if top_genres else "Fiction"
        if primary_genre in seen_top_genres and len(active_users) > 20:
            continue
        seen_top_genres.add(primary_genre)

        sample_titles = (
            user_rows.sort_values("rating", ascending=False)["title"]
            .drop_duplicates()
            .head(2)
            .tolist()
        )
        short_titles = [t.split("(")[0].strip()[:32] for t in sample_titles]
        selected.append(
            {
                "user_id": int(uid),
                "badge": "Active",
                "is_cold": False,
                "description": f"Prefers {', '.join(top_genres)} ({int(user_counts[uid])} liked books in train split).",
                "history": f"Liked: {', '.join(short_titles)}",
            }
        )
        if len(selected) >= 3:
            break

    return selected


def parse_eval_metrics(catalog_df: pd.DataFrame, user_mapping: dict) -> dict:
    """
    Collects verified model & catalog metrics for the API stats endpoint and UI.
    """
    metrics = {
        "catalog_books": int(len(catalog_df)),
        "mapped_users": int(max(0, len(user_mapping) - 2)),
        "unique_genres": int(catalog_df["main_category"].nunique()),
        "two_tower_dim": 64,
        "semantic_dim": 384,
        "hit_rate_at_10": None,
        "mrr": None,
        "evaluated_interactions": None,
    }
    if os.path.exists(EVAL_REPORT_PATH):
        with open(EVAL_REPORT_PATH, "r", encoding="utf-8") as f:
            text = f.read()
        hr_match = re.search(r"Hit Rate @ 10:\s*([\d.]+)%", text)
        mrr_match = re.search(r"Mean Reciprocal Rank \(MRR\):\s*([\d.]+)", text)
        eval_match = re.search(r"Total Evaluated Interactions:\s*(\d+)", text)
        if hr_match:
            metrics["hit_rate_at_10"] = float(hr_match.group(1))
        if mrr_match:
            metrics["mrr"] = float(mrr_match.group(1))
        if eval_match:
            metrics["evaluated_interactions"] = int(eval_match.group(1))
    return metrics


def main() -> None:
    print("=== EXPORTING LIGHTWEIGHT PRODUCTION ARTIFACTS ===")
    os.makedirs(ARTIFACTS_DIR, exist_ok=True)
    os.makedirs(ARTIFACTS_MAPPINGS_DIR, exist_ok=True)

    # 1. Load full catalog & split out bulky title_vector column
    catalog_df = pd.read_parquet(CATALOG_PATH)
    title_vectors = np.stack(catalog_df["title_vector"].values).astype(np.float16)

    keep_cols = [
        c
        for c in [
            "book_id",
            "mapped_book_id",
            "title",
            "authors",
            "main_category",
            "average_rating",
            "ratings_count",
            "original_publication_year",
            "image_url",
        ]
        if c in catalog_df.columns
    ]
    slim_catalog = catalog_df[keep_cols].copy()
    slim_catalog["authors"] = slim_catalog["authors"].fillna("Unknown Author").astype(str)
    slim_catalog["main_category"] = slim_catalog["main_category"].fillna("Fiction").astype(str)
    slim_catalog["average_rating"] = slim_catalog["average_rating"].fillna(0.0).astype(float)
    slim_catalog["image_url"] = slim_catalog["image_url"].fillna("").astype(str)

    slim_catalog_path = os.path.join(ARTIFACTS_DIR, "books_catalog.parquet")
    slim_catalog.to_parquet(slim_catalog_path, index=False)
    print(f"Saved slim catalog to {slim_catalog_path}")

    title_vec_path = os.path.join(ARTIFACTS_DIR, "title_vectors.npz")
    np.savez_compressed(title_vec_path, title_vectors=title_vectors)
    print(f"Saved compressed float16 title vectors to {title_vec_path}")

    # 2. Save book embeddings and FAISS index
    book_embeddings = np.load(EMBEDDINGS_PATH).astype(np.float32)
    emb_out_path = os.path.join(ARTIFACTS_DIR, "book_embeddings.npy")
    np.save(emb_out_path, book_embeddings)

    index_out_path = os.path.join(ARTIFACTS_DIR, "books.index")
    BookSearchIndex(dimension=64).build_and_save(book_embeddings, index_out_path)

    # 3. Export User Tower weights for pure-NumPy inference
    two_tower_model = tf.keras.models.load_model(MODEL_PATH)
    weights_out_path = os.path.join(ARTIFACTS_DIR, "user_tower_weights.npz")
    extract_user_tower_weights(two_tower_model, weights_out_path)

    # Verify Keras vs NumPy User Tower numerical parity
    user_output = two_tower_model.get_layer("user_final").output
    keras_user_tower = Model(inputs=two_tower_model.inputs[0], outputs=user_output)
    numpy_user_tower = NumpyUserTower(weights_out_path)
    sample_ids = np.array([0, 1, 2, 10, 42, 100], dtype=np.int32)
    keras_vecs = keras_user_tower.predict(sample_ids, verbose=0)
    numpy_vecs = numpy_user_tower.predict(sample_ids)
    max_diff = float(np.max(np.abs(keras_vecs - numpy_vecs)))
    print(f"Verified User Tower Keras vs NumPy max abs diff: {max_diff:.6f}")

    # 4. Copy serving mappings & generate verified sample users + model metrics
    with open(os.path.join(MAPPINGS_DIR, "user_mapping.json"), "r", encoding="utf-8") as f:
        user_mapping = json.load(f)
    with open(os.path.join(MAPPINGS_DIR, "book_mapping.json"), "r", encoding="utf-8") as f:
        book_mapping = json.load(f)

    with open(os.path.join(ARTIFACTS_MAPPINGS_DIR, "user_mapping.json"), "w", encoding="utf-8") as f:
        json.dump(user_mapping, f)
    with open(os.path.join(ARTIFACTS_MAPPINGS_DIR, "book_mapping.json"), "w", encoding="utf-8") as f:
        json.dump(book_mapping, f)

    sample_users = build_sample_users(user_mapping)
    with open(os.path.join(ARTIFACTS_DIR, "sample_users.json"), "w", encoding="utf-8") as f:
        json.dump(sample_users, f, indent=2)

    metrics = parse_eval_metrics(slim_catalog, user_mapping)
    with open(os.path.join(ARTIFACTS_DIR, "model_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print("=== PRODUCTION ARTIFACTS EXPORT COMPLETE ===")


if __name__ == "__main__":
    main()
