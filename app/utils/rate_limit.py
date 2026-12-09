"""Small in-memory sliding-window limiter. Per process: use Redis if you scale out."""
import time
from collections import deque

MAX_CLIENTS = 10_000


class RateLimiter:
    def __init__(self, per_minute: int):
        self.per_minute = per_minute
        self.hits: dict[str, deque] = {}

    def retry_after(self, client: str, now: float | None = None) -> int:
        """0 if the request is allowed (and counted), else seconds to wait."""
        if self.per_minute <= 0:
            return 0
        now = time.monotonic() if now is None else now
        if client not in self.hits and len(self.hits) >= MAX_CLIENTS:
            self.hits.pop(next(iter(self.hits)))
        window = self.hits.setdefault(client, deque())
        while window and now - window[0] >= 60:
            window.popleft()
        if len(window) >= self.per_minute:
            return int(60 - (now - window[0])) + 1
        window.append(now)
        return 0
