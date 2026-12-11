from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, HTTPException, Path as PathParam, Request
from fastapi.responses import FileResponse, JSONResponse

from .claims import Claims
from .model import ModelUnavailable, Models
from .retrieval import Evidence
from .service import Question, Service


UI = Path(__file__).resolve().parent.parent / "web"


def build_app(runtime: Path, small_url: str, large_url: str, key: str):
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        evidence = Evidence(runtime)
        models = Models(small_url, large_url, key)
        try:
            app.state.service = Service(Claims(runtime / "claims.duckdb"), evidence, models)
            yield
        finally:
            models.close()
            evidence.close()

    app = FastAPI(title="Hospital Claims QA", lifespan=lifespan)

    @app.exception_handler(ModelUnavailable)
    async def model_error(_request: Request, exc: ModelUnavailable):
        return JSONResponse({"detail": str(exc)}, status_code=503)

    @app.get("/api/status")
    def status(request: Request):
        return {"data": "synthetic", **request.app.state.service.bounds}

    @app.post("/api/questions")
    def questions(question: Question, request: Request):
        return request.app.state.service.ask(question)

    @app.get("/api/claims/{claim_id}")
    def claim(claim_id: Annotated[int, PathParam(ge=1, le=999_999_999)], request: Request):
        result = request.app.state.service.review(claim_id, "v2", {})
        if result["status"] == "clarify":
            raise HTTPException(404, detail=result["answer"])
        return result

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(UI / "index.html")

    @app.get("/app.css", include_in_schema=False)
    def style():
        return FileResponse(UI / "app.css", media_type="text/css")

    @app.get("/app.js", include_in_schema=False)
    def script():
        return FileResponse(runtime / "web" / "app.js", media_type="text/javascript")

    return app
