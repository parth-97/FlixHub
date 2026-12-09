import asyncio
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, Request

from app.models import schemas
from app.services.recommendation_service import RecommendationService

router = APIRouter(prefix="/api")


def get_service(request: Request) -> RecommendationService:
    service = request.app.state.recommender
    if service is None:
        raise HTTPException(503, "The recommendation model is not loaded")
    return service


Service = Annotated[RecommendationService, Depends(get_service)]
Title = Annotated[str | None, Query(max_length=200)]
ItemId = Annotated[str | None, Query(alias="id", max_length=20, pattern=r"^[A-Za-z0-9_-]+$")]


@router.get("/health", response_model=schemas.HealthResponse)
def health(request: Request, service: Service):
    return {"status": "ok", "titles": len(service.records),
            "tmdb_enabled": request.app.state.tmdb.enabled,
            "semantic_enabled": service.semantic_enabled, "version": request.app.version}


@router.get("/search", response_model=schemas.SearchResponse)
def search(service: Service,
           q: Annotated[str, Query(min_length=1, max_length=200)],
           limit: Annotated[int, Query(ge=1, le=25)] = 8):
    return {"query": q, "results": service.search(q, limit)}


@router.get("/recommendations", response_model=schemas.RecommendationResponse)
def recommendations(request: Request, service: Service, title: Title = None, item_id: ItemId = None,
                    limit: Annotated[int | None, Query(ge=1, le=50)] = None,
                    min_score: Annotated[float | None, Query(ge=0, le=1)] = None):
    """Give `title` or `id`. `limit` applies to movies and TV shows separately."""
    if not item_id and not (title or "").strip():
        raise HTTPException(422, "Provide a title or an id")
    settings = request.app.state.settings
    return service.recommend(
        title, item_id,
        limit=settings.default_limit if limit is None else limit,
        min_score=settings.default_min_score if min_score is None else min_score)


@router.get("/movie/{title:path}", response_model=schemas.MovieDetails)
def movie(title: str, service: Service):
    if len(title) > 200:
        raise HTTPException(422, "Title is too long")
    return service.details(title)


@router.get("/recent", response_model=schemas.RecentResponse)
def recent(service: Service, limit: Annotated[int, Query(ge=1, le=30)] = 12):
    """Latest additions by `date_added` in the dataset. This is not a popularity ranking."""
    return service.recent(limit)


@router.get("/posters", response_model=schemas.PosterResponse)
async def posters(request: Request, service: Service,
                  ids: Annotated[str, Query(max_length=1200)]):
    tmdb = request.app.state.tmdb
    wanted = [i for i in dict.fromkeys(ids.split(",")) if i in service.ids][:60]
    found = await asyncio.gather(*(tmdb.lookup(service.records[service.ids[i]]) for i in wanted))
    return {"enabled": tmdb.enabled, "posters": {i: p for i, p in zip(wanted, found) if p}}
