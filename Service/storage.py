"""
Object storage client for images, alert snapshots, datasets and the model registry.

Works against both:
  * MinIO (local docker-compose / in-cluster)  -> set S3_ENDPOINT_URL (or legacy MINIO_ENDPOINT)
  * AWS S3 (EKS)                               -> leave the endpoint empty; credentials come from
                                                  the default AWS chain (IRSA service account role)
"""
import io
import json
import os

import boto3
from botocore.client import Config
from botocore.exceptions import ClientError

from Service.config_utils import get_env_with_fallback


class MinIOStorage:
    def __init__(self):
        # S3_* names are preferred; MINIO_* are still accepted for older configs
        endpoint_key = "MINIO_ENDPOINT" if os.getenv("MINIO_ENDPOINT") and not os.getenv("S3_ENDPOINT_URL") else "S3_ENDPOINT_URL"
        endpoint = get_env_with_fallback(endpoint_key, "")  # empty -> real AWS S3
        if endpoint and "://" not in endpoint:
            secure = get_env_with_fallback("MINIO_SECURE", "false", bool)
            endpoint = f"{'https' if secure else 'http'}://{endpoint}"

        bucket_key = "MINIO_BUCKET" if os.getenv("MINIO_BUCKET") and not os.getenv("S3_BUCKET") else "S3_BUCKET"
        self.bucket_name = get_env_with_fallback(bucket_key, "wildlife-images")
        region = get_env_with_fallback("AWS_REGION", "us-east-1")

        # Explicit keys for MinIO; on AWS leave them unset so boto3 uses the IRSA / instance role
        access_key = os.getenv("MINIO_ACCESS_KEY") or os.getenv("AWS_ACCESS_KEY_ID")
        secret_key = os.getenv("MINIO_SECRET_KEY") or os.getenv("AWS_SECRET_ACCESS_KEY")
        if not access_key:
            print("[FALLBACK] MINIO_ACCESS_KEY / AWS_ACCESS_KEY_ID not found in environment. Using default fallback value: 'default AWS credential chain'")

        print(f"🔗 Object storage: {endpoint or 'AWS S3'} bucket='{self.bucket_name}'")
        self.s3 = boto3.client(
            "s3",
            endpoint_url=endpoint or None,
            aws_access_key_id=access_key or None,
            aws_secret_access_key=secret_key or None,
            region_name=region,
            config=Config(
                signature_version="s3v4",
                connect_timeout=3,
                read_timeout=30,
                retries={"max_attempts": 3, "mode": "standard"},
            ),
        )
        self._ensure_bucket_exists()

    def _ensure_bucket_exists(self):
        try:
            self.s3.head_bucket(Bucket=self.bucket_name)
        except Exception:
            try:
                self.s3.create_bucket(Bucket=self.bucket_name)
                print(f"🪣 Created bucket: '{self.bucket_name}'")
            except Exception as create_err:
                # On AWS the bucket is created by infrastructure; the role may not be allowed to create it
                print(f"⚠️ Bucket check notice for '{self.bucket_name}': {create_err}")

    # ---- objects -------------------------------------------------------------------------

    def exists(self, object_name):
        try:
            self.s3.head_object(Bucket=self.bucket_name, Key=object_name)
            return True
        except ClientError:
            return False

    def upload_file(self, file_path, object_name=None):
        """Upload a file from disk"""
        if object_name is None:
            object_name = os.path.basename(file_path)
        try:
            self.s3.upload_file(file_path, self.bucket_name, object_name)
            print(f"📤 Uploaded file: {file_path} ➔ s3://{self.bucket_name}/{object_name}")
            return object_name
        except Exception as e:
            print(f"❌ Error uploading file '{file_path}' to '{object_name}': {e}")
            return None

    def upload_fileobj(self, file_obj, object_name, content_type=None):
        """Upload a file-like object (e.g. from a FastAPI request)"""
        extra = {"ContentType": content_type} if content_type else None
        try:
            self.s3.upload_fileobj(file_obj, self.bucket_name, object_name, ExtraArgs=extra)
            return object_name
        except Exception as e:
            print(f"❌ Error uploading file object to '{object_name}': {e}")
            return None

    def put_bytes(self, data: bytes, object_name, content_type="application/octet-stream"):
        self.s3.put_object(Bucket=self.bucket_name, Key=object_name, Body=data, ContentType=content_type)
        return object_name

    def get_bytes(self, object_name) -> bytes:
        response = self.s3.get_object(Bucket=self.bucket_name, Key=object_name)
        return response["Body"].read()

    def put_json(self, data, object_name):
        return self.put_bytes(json.dumps(data, indent=2, default=str).encode("utf-8"), object_name, "application/json")

    def get_json(self, object_name, default=None):
        try:
            return json.loads(self.get_bytes(object_name))
        except ClientError:
            return default

    def download_file(self, object_name, file_path):
        """Download an object to disk"""
        try:
            parent_dir = os.path.dirname(file_path)
            if parent_dir:
                os.makedirs(parent_dir, exist_ok=True)
            self.s3.download_file(self.bucket_name, object_name, file_path)
            return file_path
        except Exception as e:
            print(f"❌ Error downloading file '{object_name}' to '{file_path}': {e}")
            return None

    def list_keys(self, prefix):
        paginator = self.s3.get_paginator("list_objects_v2")
        for page in paginator.paginate(Bucket=self.bucket_name, Prefix=prefix):
            for obj in page.get("Contents", []):
                yield obj["Key"]

    def download_prefix(self, prefix, local_dir):
        """Mirror every object under `prefix` into `local_dir` (skips files already present with the same size)"""
        count = 0
        paginator = self.s3.get_paginator("list_objects_v2")
        for page in paginator.paginate(Bucket=self.bucket_name, Prefix=prefix):
            for obj in page.get("Contents", []):
                rel = obj["Key"][len(prefix):].lstrip("/")
                if not rel:
                    continue
                dest = os.path.join(local_dir, rel)
                if os.path.exists(dest) and os.path.getsize(dest) == obj["Size"]:
                    continue
                os.makedirs(os.path.dirname(dest), exist_ok=True)
                self.s3.download_file(self.bucket_name, obj["Key"], dest)
                count += 1
        return count

    def upload_dir(self, local_dir, prefix):
        count = 0
        for root, _, files in os.walk(local_dir):
            for name in files:
                path = os.path.join(root, name)
                rel = os.path.relpath(path, local_dir).replace(os.sep, "/")
                self.s3.upload_file(path, self.bucket_name, f"{prefix.rstrip('/')}/{rel}")
                count += 1
        return count

    def open_stream(self, object_name):
        """Returns (body_stream, content_type) for proxying an object to a browser"""
        response = self.s3.get_object(Bucket=self.bucket_name, Key=object_name)
        return io.BytesIO(response["Body"].read()), response.get("ContentType") or "image/jpeg"
