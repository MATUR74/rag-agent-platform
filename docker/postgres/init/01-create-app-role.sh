#!/bin/bash
# Runs once on an empty Postgres data directory (docker-entrypoint-initdb.d).
# Creates the non-owner runtime role used by the application. The owner role
# (POSTGRES_USER) owns the tables and runs Alembic.
set -euo pipefail

: "${APP_DB_USER:=rag_app}"
: "${APP_DB_PASSWORD:?APP_DB_PASSWORD must be set}"

# psql variables + format(%I, %L) keep the script correct for any password
# (quotes, spaces, Unicode) and avoid string concatenation into SQL.
psql -v ON_ERROR_STOP=1 \
     -v app_db_user="$APP_DB_USER" \
     -v app_db_password="$APP_DB_PASSWORD" \
     --username "$POSTGRES_USER" --dbname "$POSTGRES_DB" <<-'EOSQL'
SELECT format('CREATE ROLE %I LOGIN PASSWORD %L', :'app_db_user', :'app_db_password')
WHERE NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = :'app_db_user');
\gexec

SELECT format('ALTER ROLE %I WITH LOGIN PASSWORD %L', :'app_db_user', :'app_db_password')
WHERE EXISTS (SELECT 1 FROM pg_roles WHERE rolname = :'app_db_user');
\gexec
EOSQL
