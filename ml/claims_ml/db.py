"""Shared Postgres connection settings (defaults match docker-compose.yml)."""

from __future__ import annotations

import os

import psycopg


def dsn() -> str:
    return (
        f"host={os.getenv('POSTGRES_HOST', 'localhost')} "
        f"port={os.getenv('POSTGRES_PORT', '5433')} "
        f"dbname={os.getenv('POSTGRES_DB', 'claims')} "
        f"user={os.getenv('POSTGRES_USER', 'claims')} "
        f"password={os.getenv('POSTGRES_PASSWORD', 'claims_dev_only')}"
    )


def connect() -> psycopg.Connection:
    return psycopg.connect(dsn())
