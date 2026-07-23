import os
import boto3
from botocore.client import Config

class MinIOStorage:
    def __init__(self):
        endpoint = os.getenv("MINIO_ENDPOINT", "minio:9000")
        access_key = os.getenv("MINIO_ACCESS_KEY", "minioadmin")
        secret_key = os.getenv("MINIO_SECRET_KEY", "minioadmin")
        self.bucket_name = os.getenv("MINIO_BUCKET", "wildlife-images")
        secure = os.getenv("MINIO_SECURE", "False").lower() == "true"
        
        protocol = "https" if secure else "http"
        endpoint_url = f"{protocol}://{endpoint}"
        if "://" in endpoint:
            endpoint_url = endpoint
            
        print(f"🔗 Connecting to MinIO at {endpoint_url}")
        
        self.s3 = boto3.client(
            's3',
            endpoint_url=endpoint_url,
            aws_access_key_id=access_key,
            aws_secret_access_key=secret_key,
            config=Config(signature_version='s3v4'),
            region_name='us-east-1'
        )
        self._ensure_bucket_exists()

    def _ensure_bucket_exists(self):
        import time
        for i in range(15):
            try:
                self.s3.head_bucket(Bucket=self.bucket_name)
                print(f"🪣 Bucket '{self.bucket_name}' already exists.")
                return
            except Exception as e:
                try:
                    self.s3.create_bucket(Bucket=self.bucket_name)
                    print(f"🪣 Created bucket: '{self.bucket_name}'")
                    return
                except Exception as create_err:
                    print(f"⚠️ Waiting for MinIO... (attempt {i+1}/15): {create_err}")
                    time.sleep(3)
        raise RuntimeError("Could not connect to MinIO after multiple attempts")

    def upload_file(self, file_path, object_name=None):
        """Upload a file from disk to MinIO"""
        if object_name is None:
            object_name = os.path.basename(file_path)
        try:
            self.s3.upload_file(file_path, self.bucket_name, object_name)
            print(f"📤 Uploaded file: {file_path} ➔ s3://{self.bucket_name}/{object_name}")
            return object_name
        except Exception as e:
            print(f"❌ Error uploading file '{file_path}' to '{object_name}': {e}")
            return None

    def upload_fileobj(self, file_obj, object_name):
        """Upload a file-like object (e.g. from FastAPI request) to MinIO"""
        try:
            self.s3.upload_fileobj(file_obj, self.bucket_name, object_name)
            print(f"📤 Uploaded file object ➔ s3://{self.bucket_name}/{object_name}")
            return object_name
        except Exception as e:
            print(f"❌ Error uploading file object to '{object_name}': {e}")
            return None

    def download_file(self, object_name, file_path):
        """Download an object from MinIO to disk"""
        try:
            parent_dir = os.path.dirname(file_path)
            if parent_dir:
                os.makedirs(parent_dir, exist_ok=True)
            self.s3.download_file(self.bucket_name, object_name, file_path)
            print(f"📥 Downloaded s3://{self.bucket_name}/{object_name} ➔ {file_path}")
            return file_path
        except Exception as e:
            print(f"❌ Error downloading file '{object_name}' to '{file_path}': {e}")
            return None
