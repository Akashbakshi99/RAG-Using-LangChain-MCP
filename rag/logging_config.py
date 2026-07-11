import logging
import sys


class _DefaultRequestIdFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        if not hasattr(record, "request_id"):
            record.request_id = "-"
        return True


def configure_logging(level: int = logging.INFO) -> None:
    root = logging.getLogger()
    if root.handlers:
        return
    # Log to stderr, not stdout: the FastMCP server communicates over stdio
    # (JSON-RPC on stdout), so any log line on stdout corrupts the protocol
    # stream. stderr is also the conventional stream for logs regardless.
    handler = logging.StreamHandler(sys.stderr)
    formatter = logging.Formatter(
        fmt="%(asctime)s %(levelname)s %(name)s request_id=%(request_id)s %(message)s"
    )
    handler.setFormatter(formatter)
    handler.addFilter(_DefaultRequestIdFilter())
    root.addHandler(handler)
    root.setLevel(level)


def get_logger(name: str, request_id: str = "-") -> logging.LoggerAdapter:
    logger = logging.getLogger(name)
    return logging.LoggerAdapter(logger, {"request_id": request_id})
