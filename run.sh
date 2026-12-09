#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV="$ROOT/.venv"
BACKEND_PORT="${BACKEND_PORT:-8000}"
FRONTEND_PORT="${FRONTEND_PORT:-3000}"

export APP_ENV="${APP_ENV:-test}"
export DATABASE_URL="${DATABASE_URL:-sqlite:///$ROOT/backend/prodexa.db}"
export UPLOAD_DIR="$ROOT/backend/uploaded_images"
export FAISS_INDEX_PATH="$ROOT/backend/embeddings/faiss.index"
export FAISS_MAPPING_PATH="$ROOT/backend/embeddings/faiss_mapping.json"
export CORS_ORIGINS="*"
LEGACY_DB="${LEGACY_DATABASE_PATH:-$ROOT/backend/saree.db}"

if [ ! -x "$VENV/bin/python" ]; then
  python3 -m venv "$VENV"
fi

if ! "$VENV/bin/python" -c "import fastapi, uvicorn, faiss, sqlalchemy, slowapi, structlog" 2>/dev/null; then
  "$VENV/bin/pip" install \
    'fastapi>=0.115' 'uvicorn[standard]>=0.34' 'python-multipart>=0.0.20' \
    'pydantic>=2.10' 'pydantic-settings>=2.7' 'sqlalchemy>=2.0.36' \
    'slowapi>=0.1.9' 'structlog>=24.4' 'aiofiles>=24.1' \
    'faiss-cpu~=1.14.0' 'numpy>=2,<3' 'Pillow>=11,<12'
fi

cd "$ROOT/backend"
"$VENV/bin/python" -W ignore - <<'PY'
from app.database.session import Base, engine
from app.database import models
for table in Base.metadata.tables.values():
    seen = set()
    table.indexes = {i for i in table.indexes if not (i.name in seen or seen.add(i.name))}
Base.metadata.create_all(bind=engine)
PY

# Preserve data from a previous saree-specific installation. The utility
# is idempotent and leaves the legacy database file untouched.
if [ -f "$LEGACY_DB" ]; then
  "$VENV/bin/python" -W ignore migrate_legacy.py --legacy-db "$LEGACY_DB" || \
    echo "Warning: legacy migration did not complete; continuing with the current database."
fi

"$VENV/bin/uvicorn" app.main:app --host 0.0.0.0 --port "$BACKEND_PORT" > "$ROOT/backend.log" 2>&1 &
BACKEND_PID=$!
python3 -m http.server "$FRONTEND_PORT" --directory "$ROOT/frontend" > "$ROOT/frontend.log" 2>&1 &
FRONTEND_PID=$!

cleanup() {
  kill "$BACKEND_PID" "$FRONTEND_PID" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

echo "Prodexa frontend: http://localhost:$FRONTEND_PORT"
echo "Prodexa API docs: http://localhost:$BACKEND_PORT/docs"
echo "Backend/frontend logs: $ROOT/backend.log / $ROOT/frontend.log"
echo "Press Ctrl+C to stop both servers."

wait
