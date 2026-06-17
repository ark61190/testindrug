"""FastAPI application factory for the Prime Drug Agent."""

from __future__ import annotations

import logging
import sys
from contextlib import asynccontextmanager
from typing import AsyncIterator

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import get_settings
from app.dspy_bedrock import configure_dspy
from app.routers import chat, health, structured_chat, tools
from app.tools.registry import ToolRegistry

load_dotenv()

logger = logging.getLogger(__name__)


def create_app() -> FastAPI:
    _configure_logging()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        logger.info("Starting Prime Drug Formulary AI Agent")
        configure_dspy()
        ToolRegistry().bootstrap()
        logger.info("MCP capabilities available: %s", ToolRegistry().names())
        yield
        logger.info("Stopping Prime Drug Formulary AI Agent")

    app = FastAPI(
        title="Prime Drug Formulary AI Agent",
        description="DSPy + AWS Bedrock formulary sub-agent with MCP tool capabilities.",
        version="3.1.0",
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://bc1b20460p-001:8080"],
        allow_origin_regex=r"http://(localhost|127\.0\.0\.1)(:\d+)?",
        allow_credentials=False,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["Content-Type", "X-Session-Id", "Authorization"],
        expose_headers=["*"],
    )
    app.include_router(health.router)
    app.include_router(tools.router)
    app.include_router(chat.router)
    app.include_router(structured_chat.router)
    return app


def _configure_logging() -> None:
    settings = get_settings()
    logging.basicConfig(
        stream=sys.stdout,
        level=getattr(logging, settings.log_level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
    )


app = create_app()

