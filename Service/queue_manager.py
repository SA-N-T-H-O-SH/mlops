import os
import json
import redis

class RedisQueueManager:
    def __init__(self):
        redis_url = os.getenv("REDIS_URL", "redis://redis:6379/0")
        self.queue_name = os.getenv("QUEUE_NAME", "wildlife_ingestion_queue")
        
        print(f"🔗 Connecting to Redis at {redis_url}")
        self.client = redis.Redis.from_url(redis_url, decode_responses=True)
        
        import time
        for i in range(15):
            try:
                self.client.ping()
                print("✅ Connected to Redis successfully.")
                return
            except Exception as e:
                print(f"⚠️ Waiting for Redis... (attempt {i+1}/15): {e}")
                time.sleep(2)
        raise RuntimeError("Could not connect to Redis after multiple attempts")

    def enqueue(self, task_data: dict) -> bool:
        """Push a task to the queue"""
        try:
            serialized = json.dumps(task_data)
            self.client.rpush(self.queue_name, serialized)
            return True
        except Exception as e:
            print(f"❌ Error enqueuing task: {e}")
            return False

    def dequeue(self, timeout: int = 5) -> dict:
        """Block and wait for a task from the queue. Returns None on timeout."""
        try:
            # blpop returns a tuple: (list_name, element)
            result = self.client.blpop(self.queue_name, timeout=timeout)
            if result:
                _, element = result
                return json.loads(element)
            return None
        except Exception as e:
            print(f"❌ Error dequeuing task: {e}")
            return None

    def get_length(self) -> int:
        """Get the current length of the queue (useful for scaling metrics)"""
        try:
            return self.client.llen(self.queue_name)
        except Exception as e:
            print(f"❌ Error getting queue length: {e}")
            return 0
