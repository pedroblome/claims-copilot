#!/usr/bin/env bash
# Applies db/migration/*.sql in order through psql inside the container.
# Piping over stdin keeps it working with snap-confined Docker too.
# Once the Spring Boot API is added, Flyway owns these same files.
set -euo pipefail
cd "$(dirname "$0")/.."
CONTAINER=${CONTAINER:-claims-postgres}
for f in $(ls db/migration/V*__*.sql | sort -V); do
  echo "applying $f"
  docker exec -i "$CONTAINER" psql -v ON_ERROR_STOP=1 -q -U "${POSTGRES_USER:-claims}" -d "${POSTGRES_DB:-claims}" < "$f"
done
