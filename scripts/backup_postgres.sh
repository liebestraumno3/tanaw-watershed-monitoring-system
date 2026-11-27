#!/usr/bin/env bash
set -euo pipefail

BACKUP_DIR="${BACKUP_DIR:-./backups}"
BACKUP_RETENTION_DAYS="${BACKUP_RETENTION_DAYS:-14}"
COMPOSE_FILE="${COMPOSE_FILE:-docker-compose.prod.yml}"
DB_SERVICE="${DB_SERVICE:-db}"
POSTGRES_USER="${POSTGRES_USER:-tanaw}"
POSTGRES_DB="${POSTGRES_DB:-tanaw}"

mkdir -p "$BACKUP_DIR"

timestamp="$(date -u +%Y%m%dT%H%M%SZ)"
target_file="${BACKUP_DIR}/tanaw_${POSTGRES_DB}_${timestamp}.sql.gz"
tmp_file="${target_file}.tmp"

cleanup() {
    rm -f "$tmp_file"
}
trap cleanup EXIT

if [[ -n "${DATABASE_URL:-}" ]]; then
    pg_dump "$DATABASE_URL" --no-owner --no-privileges | gzip -c > "$tmp_file"
else
    docker compose -f "$COMPOSE_FILE" exec -T "$DB_SERVICE" \
        pg_dump -U "$POSTGRES_USER" -d "$POSTGRES_DB" --no-owner --no-privileges \
        | gzip -c > "$tmp_file"
fi

if [[ ! -s "$tmp_file" ]]; then
    echo "ERROR: Backup output is empty: $tmp_file" >&2
    exit 1
fi

mv "$tmp_file" "$target_file"

if [[ "$BACKUP_RETENTION_DAYS" =~ ^[0-9]+$ ]] && [[ "$BACKUP_RETENTION_DAYS" -gt 0 ]]; then
    find "$BACKUP_DIR" -maxdepth 1 -type f -name "tanaw_${POSTGRES_DB}_*.sql.gz" -mtime +"$BACKUP_RETENTION_DAYS" -delete
fi

echo "Backup completed: $target_file"
