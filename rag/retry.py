import logging
import time
from functools import wraps
from typing import Callable, Tuple, Type, TypeVar

T = TypeVar("T")

logger = logging.getLogger(__name__)


class NonRetryableError(Exception):
    """Raised to signal an error that must never be retried (e.g. quota/429)."""


def retry_with_backoff(
    attempts: int = 3,
    backoff_seconds: float = 1.0,
    retryable_exceptions: Tuple[Type[BaseException], ...] = (ConnectionError, TimeoutError),
):
    def decorator(func: Callable[..., T]) -> Callable[..., T]:
        @wraps(func)
        def wrapper(*args, **kwargs) -> T:
            last_exc: BaseException = RuntimeError("retry_with_backoff called with attempts <= 0")
            for attempt in range(1, attempts + 1):
                try:
                    return func(*args, **kwargs)
                except NonRetryableError:
                    raise
                except retryable_exceptions as exc:
                    last_exc = exc
                    logger.warning(
                        "retryable error on attempt %s/%s calling %s: %s",
                        attempt, attempts, func.__name__, exc,
                    )
                    if attempt < attempts:
                        time.sleep(backoff_seconds * attempt)
            raise last_exc
        return wrapper
    return decorator
