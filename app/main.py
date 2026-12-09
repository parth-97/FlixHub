"""FlixHub FastAPI application."""
import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from app.api.routes import router
from app.config import Settings, get_settings
from app.services.recommendation_service import RecommendationService, TitleNotFound
from app.services.tmdb_service import TmdbService
from app.utils.rate_limit import RateLimiter

logger = logging.getLogger("flixhub")
CSP = ("default-src 'self'; img-src 'self' data: https://image.tmdb.org; "
       "style-src 'self' https://fonts.googleapis.com; font-src https://fonts.gstatic.com; "
       "object-src 'none'; base-uri 'none'; frame-ancestors 'none'")


def client_ip(request: Request, hops: int) -> str:
    """Count X-Forwarded-For from the right: entries further left can be forged."""
    forwarded = [p.strip() for p in request.headers.get("x-forwarded-for", "").split(",")
                 if p.strip()]
    if hops > 0 and len(forwarded) >= hops:
        return forwarded[-hops]
    return request.client.host if request.client else "unknown"


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    logging.basicConfig(level=settings.log_level.upper(),
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    # httpx logs full request URLs at INFO, which would include a v3 TMDB key.
    logging.getLogger("httpx").setLevel(logging.WARNING)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # Fail fast: a deploy with bad artifacts should not go live.
        app.state.recommender = RecommendationService.load(
            settings.artifacts_dir, settings.semantic_weight)
        app.state.tmdb = TmdbService(settings.tmdb_api_key.get_secret_value(),
                                     settings.tmdb_timeout)
        yield
        await app.state.tmdb.close()

    app = FastAPI(title="FlixHub API", version="1.0.0", lifespan=lifespan,
                  docs_url="/docs", redoc_url=None,
                  description="Content-based movie and TV recommendations (TF-IDF + cosine).")
    app.state.settings = settings
    app.state.recommender = None
    limiter = RateLimiter(settings.rate_limit_per_minute)

    @app.middleware("http")
    async def guard(request: Request, call_next):
        start = time.perf_counter()
        path = request.url.path
        wait = 0
        # LOG_LEVEL=DEBUG shows this, to choose TRUSTED_PROXY_HOPS for your host.
        logger.debug("X-Forwarded-For: %r", request.headers.get("x-forwarded-for"))
        if (path.startswith("/api/") and path != "/api/health" and request.method != "OPTIONS"):
            wait = limiter.retry_after(client_ip(request, settings.trusted_proxy_hops))
        if wait:
            response = JSONResponse({"detail": "Too many requests. Try again shortly."},
                                    status_code=429, headers={"Retry-After": str(wait)})
        else:
            try:
                response = await call_next(request)
            except Exception:
                logger.exception("Unhandled error on %s %s", request.method, path)
                response = JSONResponse({"detail": "Internal server error"}, status_code=500)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        if not path.startswith(("/docs", "/openapi")):   # Swagger UI loads from a CDN
            response.headers["Content-Security-Policy"] = CSP
        if path.startswith("/api/"):
            logger.info("%s %s %d %.1fms", request.method, path, response.status_code,
                        (time.perf_counter() - start) * 1000)
        return response

    if settings.cors_origin_list:   # added last, so it also wraps 429 and 500 responses
        app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origin_list,
                           allow_methods=["GET"], allow_headers=["*"])

    @app.exception_handler(TitleNotFound)
    async def not_found(_: Request, exc: TitleNotFound):
        return JSONResponse(status_code=404, content={
            "detail": f"No title matching “{exc.query}” was found.",
            "suggestions": exc.suggestions})

    app.include_router(router)
    if settings.serve_frontend and settings.frontend_dir.is_dir():
        app.mount("/", StaticFiles(directory=settings.frontend_dir, html=True), name="frontend")
    return app


app = create_app()
