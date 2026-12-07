import logging
import os
import secrets
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal, Optional

import httpx
from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from jinja2 import Environment, FileSystemLoader, select_autoescape
from pydantic import BaseModel, ConfigDict, Field
from starlette.concurrency import run_in_threadpool

from lib.api.contracts import Identifier, ProviderName
from lib.api.http import forwarded_headers
from lib.config.loader import load_config, load_project_config
from lib.ml.sentiment import SCORE_MAX, SCORE_MIN


CONFIG = load_config(Path(__file__).with_name("config.yaml"), env_var="MASTER_CONFIG")
LOGGER = logging.getLogger(__name__)
TEMPLATES = Environment(
    loader=FileSystemLoader(Path(__file__).with_name("templates")),
    autoescape=select_autoescape(["html", "xml"]),
)
UPSTREAMS = {
    service: os.environ.get(f"{service.upper()}_URL", url).rstrip("/")
    for service, url in CONFIG["services"].items()
}
TEACHER_URL = os.environ.get("TEACHER_URL", CONFIG["teacher_url"]).rstrip("/")
SCHEMA_SERVICES = ("web_master", "collector", "storage", "ml", "visualization", "teacher")
CREDENTIALS = {
    role: (
        os.environ.get(f"MONITOR_{role.upper()}_USER", values["username"]),
        os.environ.get(f"MONITOR_{role.upper()}_PASSWORD", values["password"]),
    )
    for role, values in CONFIG["local_accounts"].items()
}
PROJECT = load_project_config()
MONITORING = PROJECT["monitoring"]
SCORE_SCALE = {"min": SCORE_MIN, "max": SCORE_MAX}

app = FastAPI(
    title="Hacker News Monitor API",
    description=(
        "The public gateway for all monitor services. Sign in with HTTP Basic. "
        "Readers can view reports and scores. Administrators can also import, train and score."
    ),
)
security = HTTPBasic(auto_error=False)
Bucket = Literal["day", "week"]


def role(credentials: Optional[HTTPBasicCredentials] = Depends(security)) -> str:
    if credentials is not None:
        for name, (username, password) in CREDENTIALS.items():
            correct_user = secrets.compare_digest(credentials.username.encode(), username.encode())
            correct_password = secrets.compare_digest(credentials.password.encode(), password.encode())
            if correct_user and correct_password:
                return name
    raise HTTPException(
        401, "Sign in with a monitor account", headers={"WWW-Authenticate": 'Basic realm="News Monitor"'}
    )


def admin(current_role: str = Depends(role)) -> None:
    if current_role != "admin":
        raise HTTPException(403, "Administrator access is required for this operation")


def upstream(service: str, method: str, path: str, *, data=None, params=None):
    query = {key: value for key, value in (params or {}).items() if value is not None}
    try:
        response = httpx.request(
            method,
            UPSTREAMS[service] + path,
            json=data,
            params=query,
            timeout=CONFIG["timeouts"].get(service, CONFIG["timeouts"]["default"]),
        )
    except httpx.TimeoutException as error:
        raise HTTPException(504, f"{service} timed out") from error
    except httpx.RequestError as error:
        raise HTTPException(502, f"{service} is unavailable") from error

    try:
        payload = response.json()
    except ValueError as error:
        raise HTTPException(502, f"{service} returned an invalid response") from error
    if response.is_error:
        detail = payload.get("detail", f"{service} request failed") if isinstance(payload, dict) else payload
        raise HTTPException(response.status_code, detail)
    return payload


def entity_settings(entity: str) -> dict:
    return {
        "name": entity,
        "aliases": MONITORING["aliases"] if entity == MONITORING["query"] else [],
    }


def versioned_model(model_id: str, entity: str) -> dict:
    model = upstream("ml", "GET", f"/models/{model_id}/summary")
    if model["entity"] != entity:
        raise HTTPException(409, "The model belongs to a different entity")
    if model.get("version") is None:
        raise HTTPException(409, "Train the model before requesting scores")
    return model


def prediction_key(model: dict) -> str:
    return f'{model["id"]}:{model["version"]}'


class ImportRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    entity: Identifier
    source: Optional[ProviderName] = None
    model_id: Optional[Identifier] = None
    cursor: Optional[str] = None
    limit: int = Field(default=100, ge=1, le=100)


class ScoreRequest(BaseModel):
    model_id: Identifier
    entity: Identifier
    limit: int = Field(default=500, ge=1, le=10000)


class ImportResult(BaseModel):
    source: str
    received: int
    stored: int
    next_cursor: Optional[str]
    candidate_stories: Optional[int] = None
    relevant_stories: Optional[int] = None
    model_id: Optional[str] = None
    version: Optional[int] = None


class ScoreResult(BaseModel):
    processed: int
    stored: int
    version: int


@app.get("/health", include_in_schema=False)
def health():
    return {"status": "ok", "service": "web_master"}


@app.get("/openapi/{service}.json", include_in_schema=False)
def service_schema(service: str):
    if service not in SCHEMA_SERVICES:
        raise HTTPException(404, "Unknown service")
    if service == "web_master":
        return app.openapi()
    base_url = TEACHER_URL if service == "teacher" else UPSTREAMS[service]
    try:
        response = httpx.get(base_url + "/openapi.json", timeout=CONFIG["timeouts"]["default"])
        response.raise_for_status()
        schema = response.json()
        if (not isinstance(schema, dict) or not isinstance(schema.get("openapi"), str)
                or not isinstance(schema.get("info"), dict) or not isinstance(schema.get("paths"), dict)):
            raise ValueError("Invalid OpenAPI schema")
    except (httpx.HTTPError, ValueError) as error:
        LOGGER.exception("Could not load the OpenAPI schema for %s", service)
        raise HTTPException(502, f"{service} API schema is unavailable") from error
    return schema


@app.api_route("/services/{service}/{path:path}",
               methods=["GET", "POST", "PUT", "DELETE"],
               include_in_schema=False)
async def service_request(service: str, path: str, request: Request, current_role: str = Depends(role)):
    if service not in {"collector", "storage", "ml", "teacher"}:
        raise HTTPException(404, "Unknown service")
    if any(part in {".", ".."} for part in path.split("/")):
        raise HTTPException(404, "Unknown service operation")
    read_model = service == "ml" and request.method == "GET"
    if not read_model and current_role != "admin":
        raise HTTPException(403, "Administrator access is required for internal service requests")
    base_url = TEACHER_URL if service == "teacher" else UPSTREAMS[service]
    headers = {name: request.headers[name] for name in ("authorization", "content-type", "accept")
               if name in request.headers}
    body = await request.body()
    try:
        response = await run_in_threadpool(
            httpx.request, request.method, base_url + "/" + path,
            params=list(request.query_params.multi_items()), headers=headers, content=body,
            timeout=CONFIG["timeouts"].get(service, CONFIG["timeouts"]["default"]),
        )
    except httpx.TimeoutException as error:
        LOGGER.exception("Service request timed out for %s", service)
        raise HTTPException(504, f"{service} timed out") from error
    except httpx.RequestError as error:
        LOGGER.exception("Service request failed for %s", service)
        raise HTTPException(502, f"{service} is unavailable") from error
    outgoing = forwarded_headers(response.headers)
    model_response = path == "models" or path.startswith(("models/", "jobs/"))
    if service == "ml" and model_response and not response.is_error:
        payload = response.json()
        return JSONResponse({**payload, "score_scale": SCORE_SCALE}, status_code=response.status_code)
    return Response(content=response.content, status_code=response.status_code, headers=outgoing)


@app.get("/api/config", tags=["System"])
def public_config(current_role: str = Depends(role)):
    try:
        sources = upstream("collector", "GET", "/sources")["items"]
    except HTTPException:
        sources = []
    return {
        "role": current_role,
        "monitoring": MONITORING,
        "pipeline": PROJECT["pipeline"],
        "sources": sources,
        "score_scale": SCORE_SCALE,
    }


@app.get("/api/status", dependencies=[Depends(role)], tags=["System"])
def status():
    def probe(service):
        try:
            return service, upstream(service, "GET", "/health")
        except HTTPException as error:
            return service, {"status": "unavailable", "detail": error.detail}

    with ThreadPoolExecutor(max_workers=len(UPSTREAMS)) as executor:
        results = dict(executor.map(probe, UPSTREAMS))
    try:
        loads = upstream("collector", "GET", "/loads", params={"limit": 5})["items"]
    except HTTPException:
        loads = []
    return {"services": {"web_master": health(), **results}, "loads": loads}


def save_comments(entity, items):
    stored = 0
    for start in range(0, len(items), 5000):
        result = upstream("storage", "POST", "/comments/batch",
                          data={"entity": entity, "items": items[start:start + 5000]})
        stored += result["stored"]
    return {"stored": stored}


def import_live(request, source):
    model_id = request.model_id or PROJECT["pipeline"].get("model_id")
    if not model_id:
        raise HTTPException(409, "model_id is required for live story classification")
    model = versioned_model(model_id, request.entity)
    settings = entity_settings(request.entity)
    batch = upstream("collector", "POST", "/stories", data={
        "entity": request.entity, "source": source, "aliases": settings["aliases"],
        "cursor": request.cursor, "limit": request.limit,
    })
    candidates = batch["items"]
    selected = []
    if candidates:
        inputs = [{
            **item, "story_id": item["id"], "story_title": item["title"], "description": item["text"],
        } for item in candidates]
        result = upstream("ml", "POST", f"/models/{model_id}/predict/stories",
                          data={"items": inputs, "version": model["version"]})
        expected_ids = {item["id"] for item in candidates}
        predicted_ids = [row["story_id"] for row in result["items"]]
        if len(predicted_ids) != len(candidates) or set(predicted_ids) != expected_ids:
            raise HTTPException(502, "ML story predictions do not match the candidates")
        selected = [row["story_id"] for row in result["items"] if row["relevant"]]
    comments = []
    if selected:
        comments = upstream("collector", "POST", "/threads",
                            data={"story_ids": selected, "source": source})["items"]
    stored = save_comments(request.entity, comments)
    return {
        "source": batch["source"], "received": len(comments), "stored": stored["stored"],
        "next_cursor": batch.get("next_cursor"), "candidate_stories": len(candidates),
        "relevant_stories": len(selected), "model_id": model_id, "version": model["version"],
    }


@app.post("/api/import", dependencies=[Depends(admin)], response_model=ImportResult, tags=["Collection"])
def import_batch(request: ImportRequest):
    """Replay the snapshot or classify live stories before downloading their comments."""
    source = request.source or MONITORING["source"]
    if source == "hacker_news":
        return import_live(request, source)
    settings = entity_settings(request.entity)
    batch = upstream("collector", "POST", "/batches", data={
        **request.model_dump(exclude={"model_id"}), "source": source, "aliases": settings["aliases"],
    })
    items = batch["items"]
    stored = save_comments(request.entity, items)
    return {
        "source": batch["source"], "received": len(items), "stored": stored["stored"],
        "next_cursor": batch.get("next_cursor"),
    }


@app.get("/api/comments", dependencies=[Depends(role)], tags=["Collection"])
def comments(
    entity: Identifier,
    model_id: Optional[str] = None,
    query: Optional[str] = None,
    from_date: Optional[str] = None,
    to_date: Optional[str] = None,
    limit: int = Query(default=25, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
):
    """Read stored comments. Set model_id for scored comments and optional UTC dates.

    Without model_id, query searches the raw archive using SQLite FTS5.
    """
    if model_id:
        model = versioned_model(model_id, entity)
        return upstream(
            "storage", "GET", "/predictions",
            params={
                "entity": entity, "model_id": prediction_key(model),
                "query": query, "from_date": from_date, "to_date": to_date, "limit": limit, "offset": offset,
            },
        )
    return upstream(
        "storage", "GET", "/comments",
        params={"entity": entity, "query": query, "from_date": from_date, "to_date": to_date,
                "limit": limit, "offset": offset},
    )


@app.post(
    "/api/score", dependencies=[Depends(admin)], response_model=ScoreResult, tags=["Results"]
)
def score(request: ScoreRequest):
    """Score stored comments with a pinned model version and save the results."""
    model_id = request.model_id
    model = versioned_model(model_id, request.entity)
    processed = 0
    stored = 0
    while processed < request.limit:
        page = upstream(
            "storage",
            "GET",
            "/comments",
            params={"entity": request.entity, "offset": processed, "limit": min(100, request.limit - processed)},
        )
        if not page["items"]:
            break
        predictions = upstream(
            "ml",
            "POST",
            f"/models/{model_id}/predict",
            data={"items": page["items"], "version": model["version"]},
        )
        result = upstream(
            "storage",
            "POST",
            "/predictions/batch",
            data={
                "entity": request.entity,
                "model_id": prediction_key(model),
                "items": predictions["items"],
            },
        )
        processed += len(page["items"])
        stored += result["stored"]
        if processed >= page["total"]:
            break
    return {"processed": processed, "stored": stored, "version": model["version"]}


def model_analytics(entity, model, bucket):
    result = upstream(
        "storage",
        "GET",
        "/analytics",
        params={
            "entity": entity,
            "model_id": prediction_key(model) if model else None,
            "bucket": bucket,
        },
    )

    return {**result, "score_scale": SCORE_SCALE}


@app.get("/api/analytics", dependencies=[Depends(role)], tags=["Results"])
def analytics(entity: Identifier, model_id: Optional[str] = None, bucket: Bucket = "week"):
    """Count mentions in collected comments and report their scored sentiment and sources."""
    model = versioned_model(model_id, entity) if model_id else None
    return model_analytics(entity, model, bucket)


@app.get("/api/report", dependencies=[Depends(role)], response_class=HTMLResponse, tags=["Results"])
def report(entity: Identifier, model_id: str, bucket: Bucket = "week"):
    model = versioned_model(model_id, entity)
    data = model_analytics(entity, model, bucket)
    page = TEMPLATES.get_template("report.html").render(
        entity=entity,
        summary=data["summary"],
        sources=data["sources"],
        points=data["periods"],
        score_min=SCORE_MIN,
        score_max=SCORE_MAX,
    )
    return HTMLResponse(page, headers={"Content-Disposition": 'inline; filename="hn-monitor-report.html"'})
