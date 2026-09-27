import os
import json
try:
    import redis
except ImportError:
    redis = None

from Service.config_utils import get_env_with_fallback

class RedisQueueManager:
    def __init__(self):
        self._memory_queue = []
        raw_url = os.getenv("REDIS_URL")
        if not raw_url:
            import socket
            try:
                socket.gethostbyname("redis")
                default_url = "redis://redis:6379/0"
            except socket.gaierror:
                default_url = "redis://127.0.0.1:6379/0"
                print("[FALLBACK] Host 'redis' not resolvable. Using localhost Redis URL fallback: 'redis://127.0.0.1:6379/0'")
            redis_url = get_env_with_fallback("REDIS_URL", default_url)
        else:
            redis_url = get_env_with_fallback("REDIS_URL")

        self.queue_name = get_env_with_fallback("QUEUE_NAME", "wildlife_ingestion_queue")
        self.client = None

        is_reachable = False
        try:
            import socket
            clean_url = redis_url.replace("redis://", "").split("/")[0]
            h, p = clean_url.split(":") if ":" in clean_url else (clean_url, 6379)
            s = socket.create_connection((h, int(p)), timeout=0.3)
            s.close()
            is_reachable = True
        except Exception:
            is_reachable = False

        if is_reachable and redis is not None:
            try:
                print(f"🔗 Connecting to Redis at {redis_url}")
                self.client = redis.Redis.from_url(redis_url, decode_responses=True)
                self.client.ping()
                print("✅ Connected to Redis successfully.")
                return
            except Exception as e:
                print(f"⚠️ Redis connection notice: {e}")

        print("[FALLBACK] Using in-memory fallback queue manager.")

    def enqueue(self, task_data: dict) -> bool:
        try:
            if self.client:
                serialized = json.dumps(task_data)
                self.client.rpush(self.queue_name, serialized)
            else:
                self._memory_queue.append(task_data)
            return True
        except Exception as e:
            print(f"❌ Error enqueuing task: {e}")
            return False

    def dequeue(self, timeout: int = 5) -> dict:
        try:
            if self.client:
                result = self.client.blpop(self.queue_name, timeout=timeout)
                if result:
                    _, element = result
                    return json.loads(element)
                return None
            else:
                if self._memory_queue:
                    return self._memory_queue.pop(0)
                return None
        except Exception as e:
            print(f"❌ Error dequeuing task: {e}")
            return None

    def get_length(self) -> int:
        try:
            if self.client:
                return self.client.llen(self.queue_name)
            return len(self._memory_queue)
        except Exception as e:
            print(f"❌ Error getting queue length: {e}")
            return 0
