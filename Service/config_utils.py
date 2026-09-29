import os

# Values of variables whose name contains one of these are masked in console output
_SENSITIVE_MARKERS = ("PASSWORD", "SECRET", "TOKEN", "ACCESS_KEY", "DATABASE_URL", "BACKEND_STORE_URI")


def _display(key: str, value) -> str:
    if value is None:
        return "None"
    if any(marker in key.upper() for marker in _SENSITIVE_MARKERS):
        return "****"
    return str(value)


def get_env_with_fallback(key: str, default=None, cast_type=None):
    """
    Reads an environment variable.
    If present, logs the configured value to the console.
    If missing or empty, logs a clear fallback notice directly to the console.
    No log files are written—strictly console output. Secrets are masked.
    """
    val = os.getenv(key)
    if val is not None and val != "":
        print(f"[CONFIG] {key} = '{_display(key, val)}'")
        res = val
    else:
        print(f"[FALLBACK] {key} not found in environment. Using default fallback value: '{_display(key, default)}'")
        res = default

    if cast_type is not None and res is not None:
        try:
            if cast_type is bool:
                return str(res).strip().lower() in ("1", "true", "yes", "on")
            return cast_type(res)
        except Exception:
            return res
    return res


def get_env_list(key: str, default: str = "") -> list:
    """Comma-separated env var -> list of stripped, non-empty strings"""
    raw = get_env_with_fallback(key, default)
    return [item.strip() for item in str(raw or "").split(",") if item.strip()]
