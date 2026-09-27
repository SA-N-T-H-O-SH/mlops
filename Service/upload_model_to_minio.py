"""
Standalone script to manually upload local model weights to MinIO storage registry.
Run this script whenever MinIO is running and you want to push/seed model weights into MinIO.
"""

import os
import sys

# Ensure UTF-8 output on Windows consoles
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

# Add root project directory to sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from Service.storage import MinIOStorage

def upload_initial_model(local_path="models/wildlife_detector.pt", object_name="models/wildlife_detector.pt"):
    if not os.path.exists(local_path):
        print(f"Error: Local model file '{local_path}' does not exist.")
        return False

    print(f"Initializing MinIO connection...")
    storage = MinIOStorage()

    print(f"Uploading '{local_path}' -> s3://{storage.bucket_name}/{object_name}...")
    result = storage.upload_file(local_path, object_name)

    if result:
        print(f"Successfully uploaded model to MinIO: s3://{storage.bucket_name}/{object_name}")
        return True
    else:
        print(f"Failed to upload model to MinIO.")
        return False

if __name__ == "__main__":
    local_model = sys.argv[1] if len(sys.argv) > 1 else "models/wildlife_detector.pt"
    upload_initial_model(local_model)
