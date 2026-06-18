"""Compatibility entrypoint for FastAPI CLI.

Prefer `app.main:app`; this module keeps `fastapi dev service.py` and
`uvicorn service:app` working without maintaining a second FastAPI app.
"""

from app.main import app, create_app

__all__ = ["app", "create_app"]
