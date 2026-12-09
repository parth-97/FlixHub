from pydantic import BaseModel


class Item(BaseModel):
    id: str
    title: str
    type: str
    release_year: int | None = None
    genres: list[str] = []
    rating: str | None = None
    duration: str | None = None
    description: str | None = None
    director: str | None = None
    cast: str | None = None
    country: str | None = None
    date_added: str | None = None


class ScoredItem(Item):
    score: float


class MovieDetails(Item):
    other_matches: list[Item] = []


class SearchResponse(BaseModel):
    query: str
    results: list[Item]


class RecommendationResponse(BaseModel):
    query: Item
    other_matches: list[Item]
    movies: list[ScoredItem]
    tv_shows: list[ScoredItem]


class RecentResponse(BaseModel):
    movies: list[Item]
    tv_shows: list[Item]


class Poster(BaseModel):
    poster_url: str
    tmdb_url: str


class PosterResponse(BaseModel):
    enabled: bool
    posters: dict[str, Poster]


class HealthResponse(BaseModel):
    status: str
    titles: int
    tmdb_enabled: bool
    semantic_enabled: bool = False
    version: str
