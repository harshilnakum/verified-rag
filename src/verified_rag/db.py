import os
from importlib import resources

import psycopg


def get_database_url():
    default_url = "postgresql://rag:rag@localhost:5432/rag"
    return os.environ.get("DATABASE_URL", default_url)


def connect(url=None):
    if url is None:
        url = get_database_url()
    return psycopg.connect(url, autocommit=True)


def apply_schema(conn):
    text = load_schema()
    conn.execute(text)


def load_schema():
    package = resources.files("verified_rag")
    return package.joinpath("schema.sql").read_text()
