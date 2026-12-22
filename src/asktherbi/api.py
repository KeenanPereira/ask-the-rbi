"""HTTP API: POST /ask, GET /stats, GET /health.

    uvicorn asktherbi.api:app
"""
from __future__ import annotations

import statistics
from collections import deque
from contextlib import asynccontextmanager
from threading import Lock

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from . import db
from .answer import answer, load_threshold
from .evaluate import percentile
from .score_answers import rupees


class Question(BaseModel):
    question: str = Field(min_length=5, max_length=500)


def create_app(embedder=None, reranker=None, llm=None, connect=db.connect, threshold: float | None = None) -> FastAPI:
    """The arguments let tests pass in fakes. Left out, the real models load at start-up."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        from .embed import FastEmbedder
        from .llm import ChatLLM
        from .rerank import CrossEncoderReranker

        app.state.embedder = embedder or FastEmbedder()
        app.state.reranker = reranker or CrossEncoderReranker()
        app.state.llm = llm or ChatLLM()
        app.state.threshold = load_threshold() if threshold is None else threshold
        app.state.recent = deque(maxlen=1000)
        app.state.lock = Lock()  # one question at a time: the models already use every core
        yield

    app = FastAPI(title="RBI Compliance Q&A Desk", lifespan=lifespan)

    @app.post("/ask")
    def ask(q: Question, request: Request) -> dict:
        s = request.app.state
        try:
            with s.lock, connect() as conn:
                res = answer(conn, q.question, s.embedder, s.reranker, s.llm, s.threshold)
        except Exception as e:  # the LLM or the database is down: say so, never guess
            raise HTTPException(503, f"could not answer: {type(e).__name__}") from e
        s.recent.append((res.answered, res.timing["total_s"]))
        return {
            "answered": res.answered,
            "answer": res.answer,
            "citation": res.citation,
            "refusal_reason": res.reason or None,
            "seconds": res.timing["total_s"],
            "electricity_rs_estimate": round(rupees(res.timing["total_s"]), 5),
            "tokens": res.tokens,
        }

    @app.get("/stats")
    def stats(request: Request) -> dict:
        rows = list(request.app.state.recent)
        secs = [t for _, t in rows]
        return {
            "questions": len(rows),
            "answered": sum(a for a, _ in rows),
            "refused": sum(not a for a, _ in rows),
            "seconds_p50": round(statistics.median(secs), 2) if secs else None,
            "seconds_p95": round(percentile(secs, 0.95), 2) if secs else None,
            "electricity_rs_per_answer_estimate": round(rupees(statistics.mean(secs)), 5) if secs else None,
        }

    @app.get("/health")
    def health() -> dict:
        with connect() as conn:
            return {"ok": True, "circulars": db.counts(conn)["documents"]}

    return app


app = create_app()
