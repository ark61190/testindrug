from fastapi import Depends, FastAPI, Response, status

from ..dependencies import get_service
from ..models import QueryRequest, QueryResponse

app = FastAPI(title="Drug Formulary Subagent", version="0.2.0")


@app.get("/health")
async def health():
    return {"status": "UP", "service": "drug-formulary-subagent"}


@app.post("/v1/drug-agent/query", response_model=QueryResponse)
async def query(request: QueryRequest, service=Depends(get_service)):
    return await service.handle(request)


@app.delete("/v1/drug-agent/sessions/{session_id}", status_code=status.HTTP_204_NO_CONTENT)
async def clear_session(session_id: str, service=Depends(get_service)):
    await service.sessions.clear(session_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
