import os
import urllib.request
import time

# Configuration of URLs and local storage paths
BASE_URL = "https://raw.githubusercontent.com/zygmuntz/goodbooks-10k/master"
RAW_DATA_DIR = os.path.join("data", "raw")

FILES_TO_DOWNLOAD = {
    "books.csv": f"{BASE_URL}/books.csv",
    "ratings.csv": f"{BASE_URL}/ratings.csv",
    "tags.csv": f"{BASE_URL}/tags.csv",
    "book_tags.csv": f"{BASE_URL}/book_tags.csv"
}

def download_file(url: str, dest_path: str) -> None:
    """
    Downloads a file from a URL to a local destination path.
    """
    print(f"Downloading {url} ...")
    start_time = time.time()
    try:
        # Simple download using urllib
        urllib.request.urlretrieve(url, dest_path)
        elapsed = time.time() - start_time
        file_size = os.path.getsize(dest_path) / (1024 * 1024)
        print(f"Successfully downloaded to {dest_path} ({file_size:.2f} MB) in {elapsed:.2f}s")
    except Exception as e:
        print(f"Error downloading {url}: {e}")
        raise

def main() -> None:
    """
    Main ingestion routine. Creates raw data folders and downloads files.
    """
    print("=== STARTING DATA INGESTION ===")
    os.makedirs(RAW_DATA_DIR, exist_ok=True)
    
    for filename, url in FILES_TO_DOWNLOAD.items():
        dest_path = os.path.join(RAW_DATA_DIR, filename)
        if os.path.exists(dest_path):
            print(f"File already exists: {dest_path}. Skipping download.")
        else:
            download_file(url, dest_path)
            
    print("=== DATA INGESTION COMPLETE ===")

if __name__ == "__main__":
    main()
