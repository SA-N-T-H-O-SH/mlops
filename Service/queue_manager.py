"""
Frame queue between the gateway and the inference workers.

Uses a Redis Stream with a consumer group so it scales horizontally and never loses work:
  * every worker replica reads with XREADGROUP (each frame goes to exactly one worker)
  * a frame is only removed (XACK) after it was processed
  * frames held by a crashed worker are reclaimed after STREAM_CLAIM_IDLE_MS
  * frames that keep failing are moved to a dead-letter stream after STREAM_MAX_DELIVERIES

Falls back to an in-process queue when Redis is unreachable (single-process local dev only).
"""
import json
import os
import socket
import threading
import time
import uuid

try:
    import redis
except ImportError:
    redis = None

from Service.config_utils import get_env_with_fallback


def _default_redis_url():
    try:
        socket.gethostbyname("redis")
        return "redis://redis:6379/0"
    except socket.gaierror:
        return "redis://127.0.0.1:6379/0"


def connect_redis():
    """Returns a connected redis client, or None when Redis is unavailable"""
    redis_url = get_env_with_fallback("REDIS_URL", _default_redis_url())
    if redis is None:
        print("[FALLBACK] 'redis' package not installed. Using in-memory fallbacks.")
        return None
    try:
        client = redis.Redis.from_url(redis_url, decode_responses=True, socket_connect_timeout=2,
                                      socket_timeout=10, health_check_interval=30)
        client.ping()
        print(f"✅ Connected to Redis at {redis_url.split('@')[-1]}")
        return client
    except Exception as e:
        print(f"[FALLBACK] Redis unreachable ({e}). Using in-memory fallbacks.")
        return None


class RedisQueueManager:
    def __init__(self, client=None, consumer_name=None):
        self.stream = get_env_with_fallback("QUEUE_NAME", "wildlife_ingestion_queue")
        self.group = get_env_with_fallback("QUEUE_GROUP", "inference-workers")
        self.dead_letter_stream = f"{self.stream}:dead"
        self.max_len = get_env_with_fallback("STREAM_MAX_LEN", 100000, int)
        self.claim_idle_ms = get_env_with_fallback("STREAM_CLAIM_IDLE_MS", 60000, int)
        self.max_deliveries = get_env_with_fallback("STREAM_MAX_DELIVERIES", 3, int)
        self.consumer = consumer_name or f"{socket.gethostname()}-{uuid.uuid4().hex[:6]}"

        self.client = client if client is not None else connect_redis()
        self._memory_queue = []
        self._lock = threading.Lock()
        if self.client:
            self._ensure_group()

    def _ensure_group(self):
        try:
            self.client.xgroup_create(self.stream, self.group, id="0", mkstream=True)
            print(f"📬 Created consumer group '{self.group}' on stream '{self.stream}'")
        except Exception as e:
            if "BUSYGROUP" not in str(e):
                raise

    # ---- producer ------------------------------------------------------------------------

    def enqueue(self, task_data: dict) -> bool:
        try:
            if self.client:
                self.client.xadd(self.stream, {"payload": json.dumps(task_data)},
                                 maxlen=self.max_len, approximate=True)
            else:
                with self._lock:
                    self._memory_queue.append(task_data)
            return True
        except Exception as e:
            print(f"❌ Error enqueuing task: {e}")
            return False

    # ---- consumer ------------------------------------------------------------------------

    def dequeue(self, timeout: int = 5):
        """Returns (message_id, task) or (None, None). Call ack(message_id) once processed."""
        if not self.client:
            with self._lock:
                if self._memory_queue:
                    return "memory", self._memory_queue.pop(0)
            time.sleep(min(timeout, 1))
            return None, None
        try:
            result = self.client.xreadgroup(self.group, self.consumer, {self.stream: ">"},
                                            count=1, block=int(timeout * 1000))
            if not result:
                return None, None
            _, messages = result[0]
            message_id, fields = messages[0]
            return message_id, json.loads(fields["payload"])
        except Exception as e:
            if "NOGROUP" in str(e):
                self._ensure_group()
            else:
                print(f"❌ Error dequeuing task: {e}")
                time.sleep(1)
            return None, None

    def ack(self, message_id):
        if self.client and message_id and message_id != "memory":
            try:
                self.client.xack(self.stream, self.group, message_id)
                self.client.xdel(self.stream, message_id)
            except Exception as e:
                print(f"❌ Error acknowledging {message_id}: {e}")

    def reclaim_stale(self):
        """
        Re-deliver frames whose worker died mid-processing, and dead-letter frames that keep failing.
        Returns list of (message_id, task) now owned by this consumer.
        """
        if not self.client:
            return []
        reclaimed = []
        try:
            pending = self.client.xpending_range(self.stream, self.group, min="-", max="+",
                                                 count=50, idle=self.claim_idle_ms)
            for entry in pending:
                message_id = entry["message_id"]
                if entry["times_delivered"] >= self.max_deliveries:
                    self._dead_letter(message_id, entry["times_delivered"])
                    continue
                claimed = self.client.xclaim(self.stream, self.group, self.consumer,
                                             min_idle_time=self.claim_idle_ms, message_ids=[message_id])
                for cid, fields in claimed:
                    if fields and "payload" in fields:
                        reclaimed.append((cid, json.loads(fields["payload"])))
        except Exception as e:
            print(f"⚠️ Reclaim notice: {e}")
        return reclaimed

    def _dead_letter(self, message_id, deliveries):
        rows = self.client.xrange(self.stream, min=message_id, max=message_id)
        payload = rows[0][1].get("payload", "{}") if rows else "{}"
        self.client.xadd(self.dead_letter_stream, {"payload": payload, "source_id": message_id,
                                                   "deliveries": deliveries}, maxlen=10000, approximate=True)
        self.ack(message_id)
        print(f"☠️ Moved {message_id} to dead-letter stream after {deliveries} deliveries")

    # ---- introspection (metrics) -----------------------------------------------------------

    def get_length(self) -> int:
        """Frames waiting to be processed. Acked frames are XDEL'd, so the stream length is
        exactly: not yet delivered + delivered but still in progress."""
        try:
            if not self.client:
                return len(self._memory_queue)
            return self.client.xlen(self.stream)
        except Exception:
            return 0

    def get_stats(self) -> dict:
        stats = {"backlog": self.get_length(), "pending": 0, "consumers": 0, "dead_letter": 0}
        if not self.client:
            return stats
        try:
            for group in self.client.xinfo_groups(self.stream):
                if group["name"] == self.group:
                    stats["pending"] = int(group.get("pending") or 0)
                    stats["consumers"] = int(group.get("consumers") or 0)
            stats["dead_letter"] = self.client.xlen(self.dead_letter_stream)
        except Exception:
            pass
        return stats


class CooldownLimiter:
    """
    Alert de-duplication shared by every worker replica: one alert per (camera, species)
    per cooldown window. Uses Redis SET NX EX so it is atomic across pods.
    """

    def __init__(self, client, cooldown_seconds: int):
        self.client = client
        self.cooldown = max(int(cooldown_seconds), 0)
        self._local = {}

    def allow(self, camera_id: str, species: str) -> bool:
        if self.cooldown == 0:
            return True
        key = f"wildlife:alert_cooldown:{camera_id}:{species}"
        if self.client:
            try:
                return bool(self.client.set(key, "1", nx=True, ex=self.cooldown))
            except Exception as e:
                print(f"⚠️ Cooldown check failed, allowing alert: {e}")
                return True
        now = time.time()
        if now - self._local.get(key, 0) >= self.cooldown:
            self._local[key] = now
            return True
        return False
