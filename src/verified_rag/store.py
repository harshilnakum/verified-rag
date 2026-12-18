import hashlib

from verified_rag.embed import vector_literal


def checksum_of(data):
    return hashlib.sha256(data).hexdigest()


def source_type_of(fmt):
    if fmt not in SOURCE_TYPES:
        raise ValueError("unknown format: " + str(fmt))
    return SOURCE_TYPES[fmt]


def make_chunk_id(tenant_id, checksum, position):
    seed = tenant_id + ":" + checksum + ":" + str(position)
    return hashlib.sha256(seed.encode("utf-8")).hexdigest()[:24]


def find_document(conn, tenant_id, checksum):
    row = conn.execute(
        "SELECT doc_id FROM documents WHERE tenant_id = %s AND checksum_sha256 = %s",
        (tenant_id, checksum),
    ).fetchone()
    if row is None:
        return None
    return row[0]


def save_document(conn, tenant_id, filename, fmt, checksum, chunks, vectors):
    if len(chunks) != len(vectors):
        raise ValueError("chunks and vectors differ in length")
    source_type = source_type_of(fmt)
    with conn.transaction():
        row = conn.execute(
            "INSERT INTO documents "
            "(tenant_id, filename, source_type, checksum_sha256) "
            "VALUES (%s, %s, %s, %s) RETURNING doc_id",
            (tenant_id, filename, source_type, checksum),
        ).fetchone()
        doc_id = row[0]
        for i in range(len(chunks)):
            chunk = chunks[i]
            vector = vectors[i]
            insert_chunk(conn, doc_id, tenant_id, checksum, chunk, vector)
    return doc_id


def insert_chunk(conn, doc_id, tenant_id, checksum, chunk, vector):
    chunk_id = make_chunk_id(tenant_id, checksum, chunk.position)
    page = None
    if chunk.page_number > 0:
        page = chunk.page_number
    conn.execute(
        "INSERT INTO chunks (chunk_id, doc_id, tenant_id, section_path, "
        "page_number, is_table, content, token_count, embedding) "
        "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s::vector)",
        (
            chunk_id,
            doc_id,
            tenant_id,
            " > ".join(chunk.heading_path),
            page,
            chunk.is_table,
            chunk.text,
            max(chunk.word_count, 1),
            vector_literal(vector),
        ),
    )


SOURCE_TYPES = {"markdown": "md", "html": "html", "pdf": "pdf"}
