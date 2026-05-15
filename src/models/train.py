import os
import pandas as pd
import numpy as np
import tensorflow as tf
import json
from tensorflow.keras import layers, Model, Input, regularizers
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import time

# Configuration of paths
PROCESSED_DATA_DIR = os.path.join("data", "processed")
MAPPINGS_DIR = os.path.join(PROCESSED_DATA_DIR, "mappings")
MODEL_SAVE_PATH = os.path.join(PROCESSED_DATA_DIR, "two_tower_model.keras")

def load_mapping_size(filename: str) -> int:
    """
    Loads mapping dictionary and returns the number of vocabulary items (+1 for padding).
    """
    filepath = os.path.join(MAPPINGS_DIR, filename)
    with open(filepath, 'r') as f:
        mapping = json.load(f)
    return len(mapping) + 1  # Add 1 to account for any offset

def prepare_inputs_outputs(df: pd.DataFrame) -> tuple:
    """
    Extracts columns from DataFrame and formats them as dictionary inputs for Keras.
    """
    user_ids = df['mapped_user_id'].values.astype('int32')
    book_ids = df['mapped_book_id'].values.astype('int32')
    author_ids = df['mapped_author_id'].values.astype('int32')
    genre_ids = df['mapped_genre_id'].values.astype('int32')
    title_vectors = np.stack(df['title_vector'].values).astype('float32')
    
    x_inputs = {
        "user_input": user_ids,
        "book_input": book_ids,
        "author_input": author_ids,
        "genre_input": genre_ids,
        "title_input": title_vectors
    }
    
    y_labels = df['positive'].values.astype('float32')
    return x_inputs, y_labels

def build_two_tower_model(
    num_users: int,
    num_books: int,
    num_authors: int,
    num_genres: int,
    embedding_dim: int = 64,
    title_dim: int = 384,
    dropout_rate: float = 0.3,
    l2_reg: float = 1e-6
) -> Model:
    """
    Creates and compiles the Two-Tower Recommendation Model using the Functional API.
    """
    # ================= USER TOWER =================
    user_input = Input(shape=(1,), name='user_input')
    user_emb = layers.Embedding(
        input_dim=num_users,
        output_dim=embedding_dim,
        embeddings_regularizer=regularizers.l2(l2_reg),
        name='user_emb_layer'
    )(user_input)
    user_flat = layers.Flatten(name='user_flatten')(user_emb)
    
    # Dense projection layers
    user_dense = layers.Dense(128, activation='relu', kernel_regularizer=regularizers.l2(l2_reg))(user_flat)
    user_bn = layers.BatchNormalization()(user_dense)
    user_drop = layers.Dropout(dropout_rate)(user_bn)
    user_final = layers.Dense(embedding_dim, activation='relu', name='user_final', kernel_regularizer=regularizers.l2(l2_reg))(user_drop)
    
    # ================= BOOK TOWER =================
    # Categorical Inputs
    book_input = Input(shape=(1,), name='book_input')
    author_input = Input(shape=(1,), name='author_input')
    genre_input = Input(shape=(1,), name='genre_input')
    
    # Text Input (Title Sentence-Transformer embedding)
    title_input = Input(shape=(title_dim,), name='title_input')
    
    # Embeddings
    book_emb = layers.Embedding(
        input_dim=num_books,
        output_dim=embedding_dim,
        embeddings_regularizer=regularizers.l2(l2_reg),
        name='book_emb_layer'
    )(book_input)
    book_flat = layers.Flatten()(book_emb)
    
    author_emb = layers.Embedding(
        input_dim=num_authors,
        output_dim=32,
        embeddings_regularizer=regularizers.l2(l2_reg),
        name='author_emb_layer'
    )(author_input)
    author_flat = layers.Flatten()(author_emb)
    
    genre_emb = layers.Embedding(
        input_dim=num_genres,
        output_dim=16,
        embeddings_regularizer=regularizers.l2(l2_reg),
        name='genre_emb_layer'
    )(genre_input)
    genre_flat = layers.Flatten()(genre_emb)
    
    # Project title vector to a smaller size
    title_projected = layers.Dense(32, activation='relu', kernel_regularizer=regularizers.l2(l2_reg))(title_input)
    
    # Concatenate all book features
    book_features = layers.concatenate([book_flat, author_flat, genre_flat, title_projected])
    
    # Dense projection layers
    book_dense = layers.Dense(128, activation='relu', kernel_regularizer=regularizers.l2(l2_reg))(book_features)
    book_bn = layers.BatchNormalization()(book_dense)
    book_drop = layers.Dropout(dropout_rate)(book_bn)
    book_final = layers.Dense(embedding_dim, activation='relu', name='book_final', kernel_regularizer=regularizers.l2(l2_reg))(book_drop)
    
    # ================= INTERACTION =================
    # Compute similarity between User vector and Book vector
    # Dot product of final representations
    dot_product = layers.dot([user_final, book_final], axes=1, normalize=True, name='similarity_dot')
    
    # Rescale or feed to a sigmoid for positive recommendation probability
    # Since dot product normalized is in [-1, 1], we can map it to [0, 1] using a simple dense layer or sigmoid
    output = layers.Dense(1, activation='sigmoid', name='output')(dot_product)
    
    # Build complete model
    model = Model(
        inputs=[user_input, book_input, author_input, genre_input, title_input],
        outputs=output,
        name="TwoTowerModel"
    )
    
    # Compile
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    
    return model

def main() -> None:
    """
    Main model training routine.
    """
    print("=== STARTING MODEL TRAINING ===")
    
    # Check if vectorized splits exist
    splits = ['train', 'val', 'test']
    for split in splits:
        path = os.path.join(PROCESSED_DATA_DIR, f"{split}_vectorized.parquet")
        if not os.path.exists(path):
            print(f"Error: Vectorized split file {path} not found. Run vectorization first.")
            return
            
    # Load vocabulary sizes from mappings
    num_users = load_mapping_size("user_mapping.json")
    num_books = load_mapping_size("book_mapping.json")
    num_authors = load_mapping_size("author_mapping.json")
    num_genres = load_mapping_size("genre_mapping.json")
    
    print("Vocabulary sizes:")
    print(f"  Users: {num_users}")
    print(f"  Books: {num_books}")
    print(f"  Authors: {num_authors}")
    print(f"  Genres: {num_genres}")
    
    # Load vectorized data
    print("\nLoading vectorized datasets...")
    train_df = pd.read_parquet(os.path.join(PROCESSED_DATA_DIR, "train_vectorized.parquet"))
    val_df = pd.read_parquet(os.path.join(PROCESSED_DATA_DIR, "val_vectorized.parquet"))
    test_df = pd.read_parquet(os.path.join(PROCESSED_DATA_DIR, "test_vectorized.parquet"))
    
    # Prepare inputs and outputs
    x_train, y_train = prepare_inputs_outputs(train_df)
    x_val, y_val = prepare_inputs_outputs(val_df)
    x_test, y_test = prepare_inputs_outputs(test_df)
    
    print("\nBuilding model...")
    model = build_two_tower_model(
        num_users=num_users,
        num_books=num_books,
        num_authors=num_authors,
        num_genres=num_genres
    )
    model.summary()
    
    # Set up training callbacks
    callbacks = [
        EarlyStopping(monitor='val_loss', patience=2, restore_best_weights=True),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=1, min_lr=1e-5)
    ]
    
    # Train
    print("\nTraining model...")
    history = model.fit(
        x=x_train,
        y=y_train,
        validation_data=(x_val, y_val),
        epochs=10,
        batch_size=256,
        callbacks=callbacks
    )
    
    # Evaluate on test set
    print("\nEvaluating on test set...")
    test_loss, test_accuracy = model.evaluate(x=x_test, y=y_test)
    print(f"Test Loss: {test_loss:.4f}, Test Accuracy: {test_accuracy:.4f}")
    
    # Save model
    print(f"Saving model to {MODEL_SAVE_PATH}...")
    model.save(MODEL_SAVE_PATH)
    
    print("=== MODEL TRAINING COMPLETE ===")

if __name__ == "__main__":
    main()
