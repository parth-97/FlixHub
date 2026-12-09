"""Optional TMDB posters. Every failure degrades to "no poster"."""
import asyncio
import logging
import time

import httpx

from app.utils.preprocessing import TextCleaner

logger = logging.getLogger(__name__)
API = "https://api.themoviedb.org/3"
IMAGE = "https://image.tmdb.org/t/p/w342"
MAX_CACHE = 5000


class TmdbService:
    def __init__(self, api_key: str = "", timeout: float = 4.0, transport=None):
        self.enabled = bool(api_key)
        self._cache: dict[str, dict] = {}
        self._pause_until = 0.0
        self._semaphore = asyncio.Semaphore(8)
        params, headers = {}, {}
        if api_key.startswith("eyJ"):       # v4 read access token
            headers["Authorization"] = f"Bearer {api_key}"
        elif api_key:
            params["api_key"] = api_key
        self._client = httpx.AsyncClient(base_url=API, params=params, headers=headers,
                                         timeout=timeout, transport=transport)

    async def close(self) -> None:
        await self._client.aclose()

    async def lookup(self, record: dict) -> dict | None:
        """Return {'poster_url', 'tmdb_url'} only for a confident title and year match."""
        if not self.enabled:
            return None
        if record["id"] in self._cache:
            return self._cache[record["id"]] or None
        if time.monotonic() < self._pause_until:
            return None
        kind = "movie" if record["type"] == "Movie" else "tv"
        try:
            async with self._semaphore:
                response = await self._client.get(f"/search/{kind}",
                                                  params={"query": record["title"]})
            response.raise_for_status()
            results = response.json().get("results", [])
        except (httpx.HTTPError, ValueError, AttributeError) as exc:
            # Log the class only: the exception text can contain the URL with the key.
            logger.warning("TMDB unavailable (%s); pausing lookups for 60s", type(exc).__name__)
            self._pause_until = time.monotonic() + 60
            return None
        found = self._match(record, kind, results)
        if len(self._cache) >= MAX_CACHE:
            self._cache.pop(next(iter(self._cache)))
        self._cache[record["id"]] = found
        return found or None

    @staticmethod
    def _match(record: dict, kind: str, results: list) -> dict:
        wanted = TextCleaner.normalize(record["title"])
        for item in results:
            names = (item.get(k) for k in ("title", "name", "original_title", "original_name"))
            if not any(n and TextCleaner.normalize(n) == wanted for n in names):
                continue
            year = (item.get("release_date") or item.get("first_air_date") or "")[:4]
            expected = record["release_year"]
            if expected and year.isdigit():
                # A series' dataset year can be its latest season, later than its first air date.
                gap = expected - int(year)
                if not (-1 <= gap <= (1 if kind == "movie" else 25)):
                    continue
            elif expected:
                continue
            if item.get("poster_path"):
                return {"poster_url": IMAGE + item["poster_path"],
                        "tmdb_url": f"https://www.themoviedb.org/{kind}/{item['id']}"}
        return {}
