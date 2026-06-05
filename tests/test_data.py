import os
import json
import pandas as pd
import pytest

PROCESSED_DATA_DIR = os.path.join("data", "processed")
MAPPINGS_DIR = os.path.join(PROCESSED_DATA_DIR, "mappings")

def test_mappings_exist():
    """
    Checks that mappings for categorical features were created and are non-empty.
    """
    mappings = ["user_mapping.json", "book_mapping.json", "author_mapping.json", "genre_mapping.json"]
    for mapping in mappings:
        path = os.path.join(MAPPINGS_DIR, mapping)
        assert os.path.exists(path), f"Mapping file {mapping} does not exist."
        
        with open(path, 'r') as f:
            data = json.load(f)
            assert len(data) > 0
            assert "<UNKNOWN>" in data
            assert "<MISSING>" in data

def test_parquet_splits():
    """
    Checks that the train, validation, and test parquet splits exist,
    contain correct columns, and have no null values in mapped IDs.
    """
    splits = ["train.parquet", "val.parquet", "test.parquet"]
    expected_cols = [
        "user_id", "book_id", "authors", "main_category", 
        "rating", "positive", "mapped_user_id", "mapped_book_id", 
        "mapped_author_id", "mapped_genre_id"
    ]
    
    for split in splits:
        path = os.path.join(PROCESSED_DATA_DIR, split)
        assert os.path.exists(path), f"Split file {split} does not exist."
        
        df = pd.read_parquet(path)
        assert len(df) > 0, f"Split file {split} is empty."
        
        for col in expected_cols:
            assert col in df.columns, f"Column {col} missing in split {split}."
            
        # Verify mapped columns are integers and not null
        for col in ["mapped_user_id", "mapped_book_id", "mapped_author_id", "mapped_genre_id"]:
            assert df[col].notnull().all(), f"Null values found in {col} of split {split}."
            assert pd.api.types.is_integer_dtype(df[col]), f"Column {col} is not integer type in split {split}."
