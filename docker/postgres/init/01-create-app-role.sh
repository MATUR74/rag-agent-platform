#!/bin/bash
# Runs once on an empty Postgres data directory (docker-entrypoint-initdb.d).
# Creates the non-owner runtime role used by the application. The owner role
# (POSTGRES_USER) owns the tables and runs Alembic.
set -euo pipefail

: "${APP_DB_USER:=rag_app}"
: "${APP_DB_PASSWORD:?APP_DB_PASSWORD must be set}"

psql -v ON_ERROR_STOP=1 --username "$POSTGRES_USER" --dbname "$POSTGRES_DB" <<-EOSQL
DO \$\$
BEGIN
  IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = '${APP_DB_USER}') THEN
    CREATE ROLE ${APP_DB_USER} LOGIN PASSWORD '${APP_DB_PASSWORD}';
  ELSE
    ALTER ROLE ${APP_DB_USER} WITH LOGIN PASSWORD '${APP_DB_PASSWORD}';
  END IF;
END
\$\$;
EOSQL
