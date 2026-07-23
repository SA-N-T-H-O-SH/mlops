import os
import requests
import time

GATEWAY_URL = "http://localhost:8000/ingest"
TOKEN = "cam_secret_token_default"
ELEPHANT_IMAGE_URL = "https://upload.wikimedia.org/wikipedia/commons/3/37/African_Bush_Elephant.jpg"
LOCAL_IMAGE_PATH = "simulator/elephant.jpg"

def download_sample_image():
    if os.path.exists(LOCAL_IMAGE_PATH):
        print(f"🐘 Sample image already exists at {LOCAL_IMAGE_PATH}")
        return True
        
    print(f"📡 Downloading sample elephant image from: {ELEPHANT_IMAGE_URL}")
    try:
        headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/58.0.3029.110 Safari/537.3"}
        response = requests.get(ELEPHANT_IMAGE_URL, headers=headers, timeout=10)
        if response.status_code == 200:
            os.makedirs(os.path.dirname(LOCAL_IMAGE_PATH), exist_ok=True)
            with open(LOCAL_IMAGE_PATH, "wb") as f:
                f.write(response.content)
            print(f"✅ Elephant image saved to {LOCAL_IMAGE_PATH}")
            return True
        else:
            print(f"❌ Failed to download sample image. HTTP Status: {response.status_code}")
            return False
    except Exception as e:
        print(f"❌ Error downloading sample image: {e}")
        return False

def test_ingest():
    if not download_sample_image():
        print("❌ Cannot proceed without sample image.")
        return
        
    print(f"📤 Ingesting sample elephant image to {GATEWAY_URL}...")
    headers = {"X-Camera-Token": TOKEN}
    try:
        with open(LOCAL_IMAGE_PATH, "rb") as f:
            files = {"file": ("elephant.jpg", f, "image/jpeg")}
            response = requests.post(GATEWAY_URL, files=files, headers=headers, timeout=10)
            
        if response.status_code == 200:
            print("🎉 Frame successfully ingested!")
            print(f"Response: {response.json()}")
            print("\n⏳ Waiting 5 seconds for background worker to process...")
            time.sleep(5)
            
            # Query Database logs
            print("\n📊 Checking PostgreSQL database for recorded events...")
            # We can check database logs via the gateway container
            import subprocess
            cmd = [
                "docker-compose", "exec", "-T", "gateway", "python", "-c",
                "from Service.db import SessionLocal, DetectionEvent; s=SessionLocal(); events=s.query(DetectionEvent).all(); print(f'Total: {len(events)}'); [print(f'- Detected {e.species} (Conf: {e.confidence:.2f}) | Crossed: {e.boundary_crossed} | S3: {e.s3_key}') for e in events]"
            ]
            result = subprocess.run(cmd, capture_output=True, text=True)
            print(result.stdout)
            if result.stderr:
                print(f"Error checking DB: {result.stderr}")
        else:
            print(f"❌ Ingestion failed with status {response.status_code}: {response.text}")
    except Exception as e:
        print(f"❌ Request error: {e}")

if __name__ == "__main__":
    test_ingest()
