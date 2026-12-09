"""
Rate limiting configuration.

Uses slowapi (a Flask-Limiter-style wrapper for FastAPI/Starlette) to
protect expensive endpoints (image upload, recognition, bulk upload,
FAISS rebuild) from abuse. Limit is configurable via
RATE_LIMIT_PER_MINUTE in .env.
"""
from slowapi import Limiter
from slowapi.util import get_remote_address

from app.core.config import settings

limiter = Limiter(key_func=get_remote_address, default_limits=[f"{settings.rate_limit_per_minute}/minute"])
