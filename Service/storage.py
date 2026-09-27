import os
import boto3
from botocore.client import Config

from Service.config_utils import get_env_with_fallback

class MinIOStorage:
    def __init__(self):
        raw_endpoint = os.getenv("MINIO_ENDPOINT")
        if not raw_endpoint:
            import socket
            try:
                socket.gethostbyname("minio")
                default_ep = "minio:9000"
            except socket.gaierror:
                default_ep = "127.0.0.1:9000"
                print("[FALLBACK] Host 'minio' not resolvable. Using localhost MinIO endpoint fallback: '127.0.0.1:9000'")
            endpoint = get_env_with_fallback("MINIO_ENDPOINT", default_ep)
        else:
            endpoint = get_env_with_fallback("MINIO_ENDPOINT")

        access_key = get_env_with_fallback("MINIO_ACCESS_KEY", "minioadmin")
        secret_key = get_env_with_fallback("MINIO_SECRET_KEY", "minioadmin")
        self.bucket_name = get_env_with_fallback("MINIO_BUCKET", "wildlife-images")
        secure_val = get_env_with_fallback("MINIO_SECURE", "False")
        secure = str(secure_val).lower() == "true"
        
        protocol = "https" if secure else "http"
        endpoint_url = f"{protocol}://{endpoint}"
        if "://" in endpoint:
            endpoint_url = endpoint
            
        print(f"🔗 Connecting to MinIO at {endpoint_url}")
        self.s3 = None
        
        # Fast 0.3s socket reachability check before attempting boto3 S3 calls
        is_reachable = False
        try:
            import socket
            clean_host = endpoint.replace("http://", "").replace("https://", "")
            h, p = clean_host.split(":") if ":" in clean_host else (clean_host, 9000)
            s = socket.create_connection((h, int(p)), timeout=0.3)
            s.close()
            is_reachable = True
        except Exception:
            is_reachable = False

        if is_reachable:
            try:
                self.s3 = boto3.client(
                    's3',
                    endpoint_url=endpoint_url,
                    aws_access_key_id=access_key,
                    aws_secret_access_key=secret_key,
                    config=Config(
                        signature_version='s3v4',
                        connect_timeout=0.8,
                        read_timeout=1.0,
                        retries={'max_attempts': 1}
                    ),
                    region_name='us-east-1'
                )
                self._ensure_bucket_exists()
            except Exception as err:
                print(f"⚠️ MinIO client notice: {err}")
        else:
            print(f"⚠️ MinIO endpoint '{endpoint_url}' unreachable. Using local disk fallbacks.")

    def _ensure_bucket_exists(self):
        try:
            self.s3.head_bucket(Bucket=self.bucket_name)
            print(f"🪣 Bucket '{self.bucket_name}' already exists.")
        except Exception:
            try:
                self.s3.create_bucket(Bucket=self.bucket_name)
                print(f"🪣 Created bucket: '{self.bucket_name}'")
            except Exception as create_err:
                print(f"⚠️ MinIO bucket check notice: {create_err}")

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
