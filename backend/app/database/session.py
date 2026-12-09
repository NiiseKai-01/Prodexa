"""
Database session management.

Provides the SQLAlchemy engine, session factory, and a FastAPI
dependency (`get_db`) that yields a request-scoped session and
guarantees it is closed afterward.
"""
from contextlib import contextmanager
from typing import Generator

from sqlalchemy import create_engine, event
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.core.config import settings


class Base(DeclarativeBase):
    """Declarative base class for all ORM models."""
    pass


_is_sqlite = settings.database_url.startswith("sqlite")

# `pool_pre_ping` avoids using stale/dropped connections (common in long-running
# containers where Postgres or a proxy may close idle connections). SQLite gets
# `check_same_thread=False` because FastAPI may execute sync route handlers in a
# worker thread, and the demo still uses a normal connection pool.
engine = create_engine(
    settings.database_url,
    pool_pre_ping=True,
    pool_size=10,
    max_overflow=20,
    future=True,
    connect_args={"check_same_thread": False} if _is_sqlite else {},
)


if _is_sqlite:
    @event.listens_for(engine, "connect")
    def _enable_sqlite_foreign_keys(dbapi_connection, connection_record):  # noqa: ANN001
        """SQLite disables foreign-key enforcement by default; enable it per connection."""
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

SessionLocal = sessionmaker(
    bind=engine,
    autocommit=False,
    autoflush=False,
    future=True,
)


def get_db() -> Generator[Session, None, None]:
    """
    FastAPI dependency that yields a database session per request.

    Usage:
        def route(db: Session = Depends(get_db)): ...

    The session is always closed after the request, even on error.
    Route/service code is responsible for commit/rollback around its
    own unit of work (see `db_transaction` below for a convenience
    context manager that handles this atomically).
    """
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


@contextmanager
def db_transaction(db: Session):
    """
    Context manager that commits on success and rolls back on any
    exception, ensuring atomic database transactions.

    Usage:
        with db_transaction(db):
            db.add(obj)
            # commit happens automatically at the end of the block
    """
    try:
        yield db
        db.commit()
    except Exception:
        db.rollback()
        raise
