"""Engine, preprocessing, artifact and API tests. A tiny fixture dataset is used for tests only."""
import shutil

import httpx
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.config import BASE_DIR, Settings
from app.main import create_app
from app.services.recommendation_service import ArtifactError, RecommendationService, TitleNotFound
from app.services.tmdb_service import TmdbService
from app.utils.preprocessing import TextCleaner, clean_dataset
from app.utils.rate_limit import RateLimiter
from scripts.train_model import train


def row(sid, title, kind="Movie", year=2020, genres="Sci-Fi", desc="robot police city",
        director="Ann Lee", added="January 1, 2020", rating="PG-13"):
    return {"show_id": sid, "type": kind, "title": title, "director": director,
            "cast": "David Smith, Eve Stone", "country": "India", "date_added": added,
            "release_year": year, "rating": rating, "duration": "90 min",
            "listed_in": genres, "description": desc}


ROWS = [
    row("s1", "Robot City"),
    row("s2", "Robot City 2", year=2021),
    row("s3", "Metal Cop", "TV Show", added=" March 5, 2021"),
    row("s4", "Echo", year=1999, desc="quiet farm romance", genres="Romance", director="Bo Kim"),
    row("s5", "ECHO", "TV Show", year=2019, desc="detective hunts killer", genres="Crime"),
    row("s6", "What? (Part 1) [*]", desc=None, director=None),
    row("s7", "Amélie & Friends", genres="Romance", desc="paris waitress romance"),
    row("s8", "Robot City"),                                  # duplicate of s1
    row("s9", None),                                          # no title
    row("s10", "Bad Rating", rating="74 min"),
    row("s11", "AC/DC Live", genres="Music", desc="concert"),
]


@pytest.fixture(scope="session")
def artifacts(tmp_path_factory):
    root = tmp_path_factory.mktemp("model")
    pd.DataFrame(ROWS).to_csv(root / "data.csv", index=False)
    train(root / "data.csv", root / "artifacts")
    return root / "artifacts"


def fake_embedder(texts):
    """Stand-in for a sentence model: hashed bag of words, deterministic, no download."""
    import zlib
    out = np.zeros((len(texts), 64), dtype=np.float32)
    for i, text in enumerate(texts):
        for word in text.lower().split():
            out[i, zlib.crc32(word.encode()) % 64] += 1
    return out


@pytest.fixture(scope="session")
def hybrid_artifacts(tmp_path_factory):
    root = tmp_path_factory.mktemp("hybrid")
    pd.DataFrame(ROWS).to_csv(root / "data.csv", index=False)
    train(root / "data.csv", root / "artifacts", fake_embedder, "fake")
    return root / "artifacts"


@pytest.fixture(scope="session")
def service(artifacts):
    return RecommendationService.load(artifacts)


def make_client(artifacts, **overrides):
    values = {"artifacts_dir": artifacts, "rate_limit_per_minute": 0, "tmdb_api_key": ""}
    return TestClient(create_app(Settings(_env_file=None, **(values | overrides))))


@pytest.fixture()
def client(artifacts):
    with make_client(artifacts) as test_client:
        yield test_client


def titles(result):
    return [x["title"] for x in result["movies"] + result["tv_shows"]]


# ---- preprocessing ------------------------------------------------------------
def test_normalize():
    assert TextCleaner.normalize("  Amélie  & Friends! ") == "amelie and friends"
    assert TextCleaner.normalize("Grey's Anatomy") == "greys anatomy"
    assert TextCleaner.normalize("海的儿子") == "海的儿子"
    assert TextCleaner.normalize("한글") == "한글"


def test_names_stay_whole_tokens():
    assert TextCleaner().join_entities("David Smith, David Smith, Eve Stone") == ["davidsmith", "evestone"]


def test_cleaning_handles_duplicates_and_missing_values():
    df = clean_dataset(pd.DataFrame(ROWS))
    assert "s8" not in set(df.show_id) and "s9" not in set(df.show_id)
    assert not df[["director", "description"]].isna().any().any()
    bad = df[df.title == "Bad Rating"].iloc[0]
    assert bad.rating == "" and bad.duration == "90 min"


def test_missing_required_column():
    with pytest.raises(ValueError):
        clean_dataset(pd.DataFrame({"title": ["x"]}))


def test_minimal_dataset_trains(tmp_path):
    pd.DataFrame({"title": ["Alpha", "Beta"], "type": ["Movie", "Movie"]}).to_csv(tmp_path / "d.csv", index=False)
    train(tmp_path / "d.csv", tmp_path / "a")
    model = RecommendationService.load(tmp_path / "a")
    assert model.recommend("alpha")["query"]["release_year"] is None


# ---- engine -------------------------------------------------------------------
def test_recommend_excludes_self_and_splits_types(service):
    result = service.recommend("robot city")
    assert "Robot City" not in titles(result)
    assert result["movies"][0]["title"] == "Robot City 2"
    assert all(x["type"] == "TV Show" for x in result["tv_shows"])
    scores = [x["score"] for x in result["movies"]]
    assert scores == sorted(scores, reverse=True) and all(0 < s <= 1 for s in scores)


def test_limit_and_threshold(service):
    assert len(service.recommend("Robot City", limit=1)["movies"]) == 1
    assert all(x["score"] >= 0.3 for x in service.recommend("Robot City", min_score=0.3)["movies"])
    with pytest.raises(ValueError):
        service.recommend("Robot City", limit=0)
    with pytest.raises(ValueError):
        service.recommend("Robot City", min_score=2)


def test_title_matching(service):
    assert service.find("  ROBOT   city ")[0] == service.ids["s1"]
    assert service.find("what? (part 1) [*]")[0] == service.ids["s6"]
    assert service.find("amelie and friends")[0] == service.ids["s7"]
    for bad in ["Robot", ".*", "(", "", None, "zzzzzz"]:       # no partial or regex matches
        with pytest.raises(TitleNotFound):
            service.find(bad)


def test_duplicate_titles(service):
    index, others = service.find("Echo")
    assert service.records[index]["id"] == "s4" and [service.records[i]["id"] for i in others] == ["s5"]
    assert service.find("echo")[0] == service.ids["s5"]        # newest when spelling differs
    assert service.find(item_id="s5")[0] == service.ids["s5"]


def test_search(service):
    assert service.search("rob")[0]["title"] == "Robot City"
    assert service.search("Robt City")[0]["title"].startswith("Robot")   # typo
    assert service.search("   ") == [] and service.search("qqqqqqqq") == []


def test_not_found_has_suggestions(service):
    with pytest.raises(TitleNotFound) as error:
        service.recommend("Robot Cty")
    assert "Robot City" in error.value.suggestions


def test_corrupt_or_missing_artifacts(artifacts, tmp_path):
    with pytest.raises(ArtifactError):
        RecommendationService.load(tmp_path / "nothing")
    shutil.copytree(artifacts, tmp_path / "copy")
    with open(tmp_path / "copy" / "movie_data.csv", "a") as handle:
        handle.write("tampered\n")
    with pytest.raises(ArtifactError, match="Checksum"):
        RecommendationService.load(tmp_path / "copy")


# ---- hybrid (keyword + embeddings) -------------------------------------------
def test_hybrid_loads_and_blends(hybrid_artifacts, service):
    hybrid = RecommendationService.load(hybrid_artifacts, semantic_weight=0.6)
    assert hybrid.semantic_enabled and not service.semantic_enabled
    i = hybrid.ids["s1"]
    scores = hybrid.similarities(i)
    assert scores[i] == pytest.approx(1.0, abs=1e-2) and (scores >= 0).all()
    assert "Robot City" not in titles(hybrid.recommend("robot city"))


def test_weight_zero_equals_tfidf_only(hybrid_artifacts, service):
    off = RecommendationService.load(hybrid_artifacts, semantic_weight=0)
    assert not off.semantic_enabled
    assert np.allclose(off.similarities(0), service.similarities(0))
    with pytest.raises(ArtifactError):
        RecommendationService.load(hybrid_artifacts, semantic_weight=1.5)


def test_embedding_tampering_detected(hybrid_artifacts, tmp_path):
    shutil.copytree(hybrid_artifacts, tmp_path / "c")
    np.save(tmp_path / "c" / "embeddings.npy", np.zeros((3, 4), dtype=np.float16))
    with pytest.raises(ArtifactError, match="Checksum"):
        RecommendationService.load(tmp_path / "c")


def test_retraining_without_embeddings_removes_stale_file(hybrid_artifacts, tmp_path):
    shutil.copytree(hybrid_artifacts, tmp_path / "c")
    pd.DataFrame(ROWS).to_csv(tmp_path / "d.csv", index=False)
    train(tmp_path / "d.csv", tmp_path / "c")
    assert not (tmp_path / "c" / "embeddings.npy").exists()
    assert not RecommendationService.load(tmp_path / "c").semantic_enabled


def test_bad_embedder_output_rejected(tmp_path):
    pd.DataFrame(ROWS).to_csv(tmp_path / "d.csv", index=False)
    with pytest.raises(ValueError):
        train(tmp_path / "d.csv", tmp_path / "a", lambda texts: np.ones((2, 4)))


def test_health_reports_semantic(hybrid_artifacts):
    with make_client(hybrid_artifacts) as c:
        assert c.get("/api/health").json()["semantic_enabled"] is True


# ---- API ----------------------------------------------------------------------
def test_endpoints(client):
    assert client.get("/api/health").json()["titles"] == 9
    assert client.get("/api/search", params={"q": "robot"}).json()["results"]
    body = client.get("/api/recommendations", params={"title": "robot city", "limit": 2}).json()
    assert body["query"]["id"] == "s1" and len(body["movies"]) <= 2
    assert client.get("/api/recommendations?id=s5").json()["query"]["title"] == "ECHO"
    assert client.get("/api/movie/Echo").json()["other_matches"][0]["id"] == "s5"
    assert client.get("/api/movie/AC%2FDC%20Live").json()["id"] == "s11"
    assert client.get("/api/recent").json()["tv_shows"][0]["title"] == "Metal Cop"
    assert client.get("/api/posters?ids=s1,nope").json() == {"enabled": False, "posters": {}}
    assert "FlixHub" in client.get("/").text
    assert client.get("/docs").status_code == 200


@pytest.mark.parametrize("url", [
    "/api/search", "/api/search?q=", "/api/search?q=" + "a" * 201, "/api/recommendations",
    "/api/recommendations?title=%20%20", "/api/recommendations?title=Echo&limit=0",
    "/api/recommendations?title=Echo&limit=51", "/api/recommendations?title=Echo&limit=abc",
    "/api/recommendations?title=Echo&min_score=2", "/api/recommendations?id=%3Cscript%3E",
    "/api/movie/" + "a" * 201,
])
def test_invalid_input(client, url):
    assert client.get(url).status_code == 422


def test_404(client):
    response = client.get("/api/recommendations?title=Robot Cty")
    assert response.status_code == 404 and response.json()["suggestions"]
    assert client.get("/api/movie/nope-nothing").status_code == 404


def test_static_mount_does_not_leak_files(client):
    for path in ["/../app/config.py", "/%2e%2e/requirements.txt", "/.env"]:
        assert client.get(path).status_code == 404


def test_rate_limit_and_cors(artifacts):
    origin = "https://flix.example"
    with make_client(artifacts, rate_limit_per_minute=2, cors_origins=origin) as c:
        codes = [c.get("/api/recent", headers={"Origin": origin}) for _ in range(3)]
        assert [r.status_code for r in codes] == [200, 200, 429]
        assert codes[-1].headers["access-control-allow-origin"] == origin
        assert c.get("/api/health").status_code == 200


def test_limiter_window_resets():
    limiter = RateLimiter(1)
    assert limiter.retry_after("a", now=0) == 0
    assert limiter.retry_after("a", now=1) > 0
    assert limiter.retry_after("a", now=61) == 0


def test_bad_artifacts_stop_startup(tmp_path):
    with pytest.raises(ArtifactError):
        with make_client(tmp_path):
            pass


# ---- TMDB (mocked: no network in tests) --------------------------------------
RECORD = {"id": "s1", "title": "Robot City", "type": "Movie", "release_year": 2020}


def run_lookup(handler, record=RECORD):
    import asyncio

    async def go():
        tmdb = TmdbService("k", transport=httpx.MockTransport(handler))
        try:
            return await tmdb.lookup(record)
        finally:
            await tmdb.close()
    return asyncio.run(go())


def test_tmdb_match_requires_title_and_year():
    def reply(year, name="Robot City"):
        item = {"id": 7, "title": name, "release_date": f"{year}-01-01", "poster_path": "/p.jpg"}
        return lambda request: httpx.Response(200, json={"results": [item]})
    assert run_lookup(reply(2020))["poster_url"].endswith("/p.jpg")
    assert run_lookup(reply(1980)) is None
    assert run_lookup(reply(2020, "Other Film")) is None


@pytest.mark.parametrize("handler", [
    lambda r: httpx.Response(401), lambda r: httpx.Response(200, text="not json"),
    lambda r: (_ for _ in ()).throw(httpx.ConnectTimeout("down")),
])
def test_tmdb_failures_are_silent(handler):
    assert run_lookup(handler) is None


# ---- the shipped model --------------------------------------------------------
def test_shipped_artifacts():
    model = RecommendationService.load(BASE_DIR / "artifacts")
    result = model.recommend("chappie")
    assert "District 9" in [x["title"] for x in result["movies"]]
    assert len(result["movies"]) == 10 and "Chappie" not in titles(result)
    assert "Narcos: Mexico" in [x["title"] for x in model.recommend("Narcos")["tv_shows"][:3]]
