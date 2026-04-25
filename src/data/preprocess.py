import os
import pandas as pd
import numpy as np
import json
from sklearn.model_selection import train_test_split

# Configuration of paths
RAW_DATA_DIR = os.path.join("data", "raw")
PROCESSED_DATA_DIR = os.path.join("data", "processed")
MAPPINGS_DIR = os.path.join(PROCESSED_DATA_DIR, "mappings")

# Sample size for training (200k interactions to make it fast to run on CPU)
SAMPLE_SIZE = 200000

# Mapping of book tags to standard genres
GENRE_MAPPING = {
    'fiction': 'Fiction',
    'fantasy': 'Fantasy',
    'romance': 'Romance',
    'mystery': 'Mystery & Thriller',
    'thriller': 'Mystery & Thriller',
    'crime': 'Mystery & Thriller',
    'sci-fi': 'Sci-Fi & Fantasy',
    'science-fiction': 'Sci-Fi & Fantasy',
    'dystopian': 'Sci-Fi & Fantasy',
    'classics': 'Classics',
    'historical-fiction': 'Historical Fiction',
    'history': 'History & Biography',
    'biography': 'History & Biography',
    'autobiography': 'History & Biography',
    'memoir': 'History & Biography',
    'non-fiction': 'Non-Fiction',
    'nonfiction': 'Non-Fiction',
    'poetry': 'Poetry',
    'young-adult': 'Young Adult',
    'ya': 'Young Adult',
    'children': 'Childrens Books',
    'graphic-novels': 'Comics & Graphic Novels',
    'comics': 'Comics & Graphic Novels',
    'manga': 'Comics & Graphic Novels',
    'horror': 'Horror',
    'self-help': 'Self-Help',
    'business': 'Business & Finance'
}

def resolve_genres(books_df: pd.DataFrame, book_tags_df: pd.DataFrame, tags_df: pd.DataFrame) -> pd.DataFrame:
    """
    Resolves the main genre for each book based on user tags.
    """
    print("Resolving book genres from tags...")
    
    # Standardize tag names for matching
    tags_df['tag_name_clean'] = tags_df['tag_name'].str.lower().str.strip()
    
    # Filter tags to only those that exist in our genre mapping
    valid_tags = tags_df[tags_df['tag_name_clean'].isin(GENRE_MAPPING.keys())]
    
    # Merge book_tags with valid tags
    book_valid_tags = pd.merge(
        book_tags_df,
        valid_tags,
        on='tag_id',
        how='inner'
    )
    
    # For each book, get the tag with the highest count
    # Sort by book_id and count descending
    book_valid_tags_sorted = book_valid_tags.sort_values(
        by=['goodreads_book_id', 'count'], 
        ascending=[True, False]
    )
    
    # Group by book_id and pick the first one (highest count)
    top_genres = book_valid_tags_sorted.groupby('goodreads_book_id').first().reset_index()
    
    # Map tag names to standard genres
    top_genres['main_category'] = top_genres['tag_name_clean'].map(GENRE_MAPPING)
    
    # Merge back into books dataframe
    books_with_genre = pd.merge(
        books_df,
        top_genres[['goodreads_book_id', 'main_category']],
        on='goodreads_book_id',
        how='left'
    )
    
    # Fill missing genres with 'Fiction'
    books_with_genre['main_category'] = books_with_genre['main_category'].fillna('Fiction')
    
    print(f"Resolved genres. Unique genres count: {books_with_genre['main_category'].nunique()}")
    print(books_with_genre['main_category'].value_counts().head(5))
    
    return books_with_genre

def create_mapping(dataframe: pd.DataFrame, column_name: str, output_path: str) -> dict:
    """
    Creates an ID mapping for a categorical column, starting IDs at 2.
    """
    print(f"Creating mapping for: {column_name}")
    unique_vals = dataframe[column_name].dropna().unique()
    
    # Map values to integers starting at 2 (0 and 1 reserved)
    mapping = {}
    for i, val in enumerate(unique_vals):
        # Convert numpy types to native Python types
        if isinstance(val, (np.integer, np.int64)):
            key = str(int(val))
        elif isinstance(val, (np.floating, np.float64)):
            key = str(float(val))
        else:
            key = str(val)
        mapping[key] = int(i + 2)
        
    mapping['<UNKNOWN>'] = 0
    mapping['<MISSING>'] = 1
    
    with open(output_path, 'w') as f:
        json.dump(mapping, f, indent=4)
        
    print(f"Saved {len(mapping)} mappings to {output_path}")
    return mapping

def main() -> None:
    """
    Main preprocessing routine.
    """
    print("=== STARTING DATA PREPROCESSING ===")
    
    # Check if raw files exist
    required_files = ["books.csv", "ratings.csv", "tags.csv", "book_tags.csv"]
    for f in required_files:
        if not os.path.exists(os.path.join(RAW_DATA_DIR, f)):
            print(f"Error: Missing raw file {f}. Please run ingest script first.")
            return
            
    # Load raw datasets
    print("Loading raw CSV files...")
    books = pd.read_csv(os.path.join(RAW_DATA_DIR, "books.csv"))
    ratings = pd.read_csv(os.path.join(RAW_DATA_DIR, "ratings.csv"))
    tags = pd.read_csv(os.path.join(RAW_DATA_DIR, "tags.csv"))
    book_tags = pd.read_csv(os.path.join(RAW_DATA_DIR, "book_tags.csv"))
    
    # Resolve book genres
    books_processed = resolve_genres(books, book_tags, tags)
    
    # Fill missing authors
    books_processed['authors'] = books_processed['authors'].fillna("Unknown Author")
    
    # Merge ratings with book metadata
    print("Merging ratings with book metadata...")
    merged_df = pd.merge(
        ratings,
        books_processed[['book_id', 'title', 'authors', 'main_category']],
        on='book_id',
        how='inner'
    )
    
    # Create target variable: 1 if rating >= 4, else 0
    merged_df['positive'] = (merged_df['rating'] >= 4).astype(int)
    
    print(f"Total merged interactions: {len(merged_df):,}")
    print(f"Positive rate: {merged_df['positive'].mean():.2%}")
    
    # Sample the interactions to keep training lightweight
    if len(merged_df) > SAMPLE_SIZE:
        print(f"Sampling {SAMPLE_SIZE:,} interactions for training...")
        merged_df = merged_df.sample(n=SAMPLE_SIZE, random_state=42).reset_index(drop=True)
        
    # Split into train, val, test (80/10/10)
    print("Splitting dataset into train/val/test...")
    train_df, temp_df = train_test_split(merged_df, test_size=0.20, random_state=42, stratify=merged_df['positive'])
    val_df, test_df = train_test_split(temp_df, test_size=0.50, random_state=42, stratify=temp_df['positive'])
    
    # Create output directories
    os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)
    os.makedirs(MAPPINGS_DIR, exist_ok=True)
    
    # Create mappings based on TRAINING set only to prevent data leakage
    user_map = create_mapping(train_df, 'user_id', os.path.join(MAPPINGS_DIR, 'user_mapping.json'))
    book_map = create_mapping(train_df, 'book_id', os.path.join(MAPPINGS_DIR, 'book_mapping.json'))
    author_map = create_mapping(train_df, 'authors', os.path.join(MAPPINGS_DIR, 'author_mapping.json'))
    genre_map = create_mapping(train_df, 'main_category', os.path.join(MAPPINGS_DIR, 'genre_mapping.json'))
    
    # Apply mappings helper function
    def apply_map(val, mapping):
        if isinstance(val, (int, np.integer, np.int64)):
            key = str(int(val))
        elif isinstance(val, (float, np.floating, np.float64)):
            key = str(float(val))
        else:
            key = str(val)
        return mapping.get(key, mapping['<UNKNOWN>'])
        
    # Apply mappings to all splits
    print("Applying categorical mappings...")
    for split_name, df in [('train', train_df), ('val', val_df), ('test', test_df)]:
        df['mapped_user_id'] = df['user_id'].apply(lambda x: apply_map(x, user_map))
        df['mapped_book_id'] = df['book_id'].apply(lambda x: apply_map(x, book_map))
        df['mapped_author_id'] = df['authors'].apply(lambda x: apply_map(x, author_map))
        df['mapped_genre_id'] = df['main_category'].apply(lambda x: apply_map(x, genre_map))
        
        # Save to parquet
        dest_file = os.path.join(PROCESSED_DATA_DIR, f"{split_name}.parquet")
        df.to_parquet(dest_file, index=False)
        print(f"Saved {split_name} split to {dest_file} ({len(df):,} rows)")
        
    print("=== DATA PREPROCESSING COMPLETE ===")

if __name__ == "__main__":
    main()
