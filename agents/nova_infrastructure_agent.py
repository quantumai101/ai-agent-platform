"""
NOVA - Infrastructure Agent
============================
Builds and deploys AI services and APIs for inference and retrieval.
Covers: LLMs, RAG, ML models, agents on Azure/AKS.

JD Tasks:
- Build and deploy AI services and APIs
- Operate AI workloads with clear SLIs/SLOs (availability, latency, cost)
- Translate business requirements into technical deliverables
"""

import asyncio
import os
import time
import logging
import json
from dataclasses import dataclass
from typing import Optional

import anthropic
from fastapi import FastAPI, Security, HTTPException, Depends
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from pydantic import BaseModel
from prometheus_client import Counter, Histogram, generate_latest
from azure.identity import DefaultAzureCredential
from openai import AzureOpenAI
import mlflow

logging.basicConfig(level=logging.INFO, format="%(asctime)s [NOVA] %(levelname)s %(message)s")
logger = logging.getLogger("nova")

# ── SLI/SLO Metrics ──────────────────────────────────────────────────────────
requests_total   = Counter("rag_requests_total",   "Total RAG inference requests", ["status"])
latency_hist     = Histogram("rag_latency_seconds", "RAG request latency",
                             buckets=[.1, .2, .4, .6, .8, 1.0, 2.0, 5.0])
tokens_used      = Counter("rag_tokens_total",     "Total tokens consumed")

SLO_P99_LATENCY_MS = 800   # ms
SLO_ERROR_RATE     = 0.01  # 1%
SLO_AVAILABILITY   = 0.999 # 99.9%


# ── Request / Response models ─────────────────────────────────────────────────
class InferRequest(BaseModel):
    messages: list[dict]
    max_tokens: int = 1000
    retrieval_index: Optional[str] = "default"

class InferResponse(BaseModel):
    result: str
    tokens_used: int
    latency_ms: float
    sources: list[str] = []


# ── RAG Inference Service ─────────────────────────────────────────────────────
class RAGInferenceService:
    def __init__(self):
        self.credential  = DefaultAzureCredential()
        self.aoai_client = AzureOpenAI(
            azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
            api_key=os.environ.get("AZURE_OPENAI_KEY"),       # or managed identity
            api_version="2024-02-01",
        )
        self.claude = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))
        self.deployment = os.environ.get("AOAI_DEPLOYMENT", "gpt-4o")
        logger.info("RAGInferenceService initialised.")

    def retrieve_context(self, query: str, index: str) -> list[str]:
        """Azure AI Search retrieval (stub — wire to your search client)."""
        # from azure.search.documents import SearchClient
        # client = SearchClient(endpoint, index, self.credential)
        # results = client.search(query, top=5)
        # return [r["content"] for r in results]
        logger.info(f"Retrieving context from index '{index}' for query: {query[:60]}...")
        return ["[Retrieved context chunk 1]", "[Retrieved context chunk 2]"]

    def infer(self, request: InferRequest) -> InferResponse:
        start = time.time()
        try:
            # 1. Retrieve
            user_query = next(
                (m["content"] for m in reversed(request.messages) if m["role"] == "user"), ""
            )
            sources = self.retrieve_context(user_query, request.retrieval_index)

            # 2. Augment prompt
            augmented = request.messages.copy()
            if sources:
                context_block = "\n\n".join(sources)
                augmented.insert(0, {
                    "role": "system",
                    "content": f"Use the following retrieved context:\n\n{context_block}"
                })

            # 3. Generate
            with mlflow.start_run(run_name="rag-inference", nested=True):
                response = self.aoai_client.chat.completions.create(
                    model=self.deployment,
                    messages=augmented,
                    max_tokens=request.max_tokens,
                )
                result_text  = response.choices[0].message.content
                token_count  = response.usage.total_tokens
                latency_ms   = (time.time() - start) * 1000

                mlflow.log_metrics({"latency_ms": latency_ms, "tokens": token_count})

            # 4. Record SLI metrics
            latency_hist.observe(latency_ms / 1000)
            tokens_used.inc(token_count)
            requests_total.labels(status="success").inc()

            logger.info(f"Inference OK — {latency_ms:.0f}ms | {token_count} tokens")
            return InferResponse(
                result=result_text,
                tokens_used=token_count,
                latency_ms=round(latency_ms, 2),
                sources=sources,
            )

        except Exception as exc:
            requests_total.labels(status="error").inc()
            logger.error(f"Inference failed: {exc}")
            raise HTTPException(status_code=503, detail=str(exc))


# ── FastAPI App ───────────────────────────────────────────────────────────────
app     = FastAPI(title="RAG Inference API", version="1.2.0")
bearer  = HTTPBearer()
service = RAGInferenceService()

def verify_token(creds: HTTPAuthorizationCredentials = Depends(bearer)):
    """Validate bearer token (wire to Azure AD / your auth provider)."""
    if not creds.credentials:
        raise HTTPException(status_code=401, detail="Missing token")
    return creds.credentials

@app.post("/v1/infer", response_model=InferResponse)
async def infer(req: InferRequest, _token: str = Security(verify_token)):
    return service.infer(req)

@app.get("/healthz")
async def health():
    return {"status": "ok"}

@app.get("/metrics")
async def metrics():
    from fastapi.responses import PlainTextResponse
    return PlainTextResponse(generate_latest())


# ── SLO Watchdog ─────────────────────────────────────────────────────────────
class SLOWatchdog:
    """Periodically checks SLOs and triggers alerts if breached."""

    def check(self, p99_latency_ms: float, error_rate: float) -> dict:
        violations = []
        if p99_latency_ms > SLO_P99_LATENCY_MS:
            violations.append(f"p99 latency {p99_latency_ms:.0f}ms > {SLO_P99_LATENCY_MS}ms SLO")
        if error_rate > SLO_ERROR_RATE:
            violations.append(f"error rate {error_rate:.2%} > {SLO_ERROR_RATE:.2%} SLO")

        status = "BREACH" if violations else "OK"
        logger.warning(f"SLO {status}: {violations}") if violations else logger.info("SLOs healthy ✓")
        return {"status": status, "violations": violations}


if __name__ == "__main__":
    import uvicorn
    mlflow.set_experiment("rag-inference-service")
    uvicorn.run(app, host="0.0.0.0", port=8000)
