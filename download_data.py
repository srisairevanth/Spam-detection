import os
import urllib.request
import zipfile
import io

DATA_URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
DATA_DIR = "data"
DEST_FILE = os.path.join(DATA_DIR, "SMSSpamCollection")

def download_data():
    if not os.path.exists(DATA_DIR):
        os.makedirs(DATA_DIR)
        print(f"Created directory: {DATA_DIR}")

    if os.path.exists(DEST_FILE):
        print("Dataset already exists.")
        return

    print(f"Downloading data from {DATA_URL}...")
    try:
        response = urllib.request.urlopen(DATA_URL)
        with zipfile.ZipFile(io.BytesIO(response.read())) as z:
            print("Extracting files...")
            z.extractall(DATA_DIR)
        print("Download and extraction complete.")
        
        # Verify file exists
        if os.path.exists(DEST_FILE):
             print(f"Success! File located at {DEST_FILE}")
        else:
             # Sometimes the zip structure is different, let's list the dir
             print(f"Extraction done. Contents of {DATA_DIR}: {os.listdir(DATA_DIR)}")

    except Exception as e:
        print(f"Error downloading data: {e}")

if __name__ == "__main__":
    download_data()
