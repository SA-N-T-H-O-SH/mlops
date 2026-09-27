import os

def get_env_with_fallback(key: str, default=None, cast_type=None):
    """
    Reads an environment variable. 
    If present, logs the configured value to the console.
    If missing or empty, logs a clear fallback notice directly to the console.
    No log files are written—strictly console output.
    """
    val = os.getenv(key)
    if val is not None and val != "":
        print(f"[CONFIG] {key} = '{val}'")
        res = val
    else:
        print(f"[FALLBACK] {key} not found in environment. Using default fallback value: '{default}'")
        res = default

    if cast_type is not None and res is not None:
        try:
            return cast_type(res)
        except Exception:
            return res
    return res
