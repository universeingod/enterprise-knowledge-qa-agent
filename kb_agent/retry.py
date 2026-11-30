import time, logging
from functools import wraps

def retry(retries: int = 2, delay: float = 1.0):
    """失败重试装饰器：重试 retries 次，间隔递增。"""
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            for i in range(retries + 1):
                try:
                    return func(*args, **kwargs)
                except Exception as e:
                    if i == retries:
                        raise
                    logging.getLogger(__name__).warning(
                        f"{func.__name__} 失败 （{type(e).__name__}），{delay*(i + 1):.0f}s 后重试 {i+1}/{retries}"
                    )
                    time.sleep(delay * (i + 1))
        return wrapper
    return decorator
            