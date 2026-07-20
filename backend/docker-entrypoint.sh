#!/bin/sh
# Docker entrypoint for the backend service.
#
# Waits for Postgres to accept connections (avoids the classic Compose
# race condition where the backend starts before the DB is ready),
# runs Alembic migrations to bring the schema up to date, then execs
# the container's CMD (Uvicorn) as PID 1 so signals propagate correctly.

set -e

: "${POSTGRES_HOST:=postgres}"
: "${POSTGRES_PORT:=5432}"

echo "Waiting for Postgres at ${POSTGRES_HOST}:${POSTGRES_PORT}..."
until python -c "
import socket
import sys
s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
s.settimeout(2)
try:
    s.connect(('${POSTGRES_HOST}', ${POSTGRES_PORT}))
    s.close()
    sys.exit(0)
except OSError:
    sys.exit(1)
"; do
  echo "Postgres is unavailable - sleeping"
  sleep 2
done

echo "Postgres is up - running migrations"
alembic upgrade head

echo "Starting application"
exec "$@"
