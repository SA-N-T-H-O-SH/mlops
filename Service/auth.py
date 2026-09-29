"""
Password login for the web console (alerts, review, models).

A signed, HttpOnly session cookie (HMAC-SHA256, stdlib only) is issued after a successful login.
Credentials come from CONSOLE_USERNAME / CONSOLE_PASSWORD (k8s secret), CONSOLE_SESSION_SECRET
signs the cookie. Serve the console over HTTPS (ALB + ACM certificate) so the cookie is protected.
"""
import base64
import hashlib
import hmac
import secrets
import time

from fastapi import Request
from fastapi.responses import JSONResponse, RedirectResponse

from Service.config_utils import get_env_with_fallback

COOKIE_NAME = "wildlife_session"
USERNAME = get_env_with_fallback("CONSOLE_USERNAME", "admin")
PASSWORD = get_env_with_fallback("CONSOLE_PASSWORD", "admin")
SESSION_TTL = get_env_with_fallback("CONSOLE_SESSION_HOURS", 12, int) * 3600
COOKIE_SECURE = get_env_with_fallback("CONSOLE_COOKIE_SECURE", "false", bool)
_secret = get_env_with_fallback("CONSOLE_SESSION_SECRET", "")
if not _secret:
    # Random per process: sessions don't survive restarts and aren't shared between replicas
    print("[FALLBACK] CONSOLE_SESSION_SECRET not set: using a random per-process secret (set it when running >1 replica).")
    _secret = secrets.token_hex(32)
SECRET = _secret.encode()

if PASSWORD == "admin":
    print("⚠️ CONSOLE_PASSWORD is the default 'admin' - change it before exposing the console.")

PUBLIC_PATHS = ("/login", "/health", "/ready", "/metrics", "/static/")


def check_credentials(username: str, password: str) -> bool:
    return hmac.compare_digest(username or "", USERNAME) and hmac.compare_digest(password or "", PASSWORD)


def _sign(payload: str) -> str:
    return hmac.new(SECRET, payload.encode(), hashlib.sha256).hexdigest()


def issue_token(username: str) -> str:
    payload = f"{username}|{int(time.time()) + SESSION_TTL}"
    return base64.urlsafe_b64encode(f"{payload}|{_sign(payload)}".encode()).decode()


def verify_token(token: str):
    try:
        username, expires, signature = base64.urlsafe_b64decode(token.encode()).decode().rsplit("|", 2)
    except Exception:
        return None
    if not hmac.compare_digest(signature, _sign(f"{username}|{expires}")) or int(expires) < time.time():
        return None
    return username


def current_user(request: Request) -> str:
    return getattr(request.state, "user", None) or "unknown"


async def auth_middleware(request: Request, call_next):
    path = request.url.path
    if any(path == p or path.startswith(p) for p in PUBLIC_PATHS):
        return await call_next(request)
    user = verify_token(request.cookies.get(COOKIE_NAME, ""))
    if not user:
        if path.startswith("/api/") or request.method != "GET":
            return JSONResponse({"detail": "Not authenticated"}, status_code=401)
        return RedirectResponse(f"/login?next={path}", status_code=303)
    request.state.user = user
    return await call_next(request)


def set_session_cookie(response, username):
    response.set_cookie(COOKIE_NAME, issue_token(username), max_age=SESSION_TTL, httponly=True,
                        samesite="lax", secure=COOKIE_SECURE)
    return response
