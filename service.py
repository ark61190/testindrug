"""FastAPI CLI entrypoint.

Start locally with:
    fastapi dev service.py
"""

from app.main import app, create_app

__all__ = ["app", "create_app"]
