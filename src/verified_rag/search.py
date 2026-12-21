from dataclasses import dataclass

from verified_rag.embed import vector_literal

DEFAULT_LIMIT = 50
DEFAULT_TOP_K = 10
RRF_K = 60
DENSE_WEIGHT = 0.6
KEYWORD_WEIGHT = 0.4


@dataclass
class Hit:
    chunk_id: str
    doc_id: int
    filename: str
    section_path: str
    page_number: int | None
    is_table: bool
    content: str
    score: float = 0.0
    dense_rank: int = 0
    keyword_rank: int = 0
    rerank_score: float = 0.0


def search(
    conn,
    embedder,
    tenant_id,
    query,
    limit=DEFAULT_LIMIT,
    top_k=DEFAULT_TOP_K,
):
    if query.strip() == "":
        return []
    vector = embedder.embed_query(query)
    dense = dense_search(conn, tenant_id, vector, limit)
    keyword = keyword_search(conn, tenant_id, query, limit)
    fused = fuse(dense, keyword)
    return fused[:top_k]


def dense_search(conn, tenant_id, vector, limit=DEFAULT_LIMIT):
    sql = (
        SELECT_COLUMNS
        + "FROM chunks c JOIN documents d ON d.doc_id = c.doc_id "
        + "WHERE c.tenant_id = %s "
        + "ORDER BY c.embedding <=> %s::vector, c.chunk_id "
        + "LIMIT %s"
    )
    literal = vector_literal(vector)
    rows = conn.execute(sql, (tenant_id, literal, limit)).fetchall()
    return rows_to_hits(rows)


def keyword_search(conn, tenant_id, query, limit=DEFAULT_LIMIT):
    if query.strip() == "":
        return []
    sql = (
        "WITH q AS (SELECT "
        "replace(plainto_tsquery('english', %s)::text, ' & ', ' | ')"
        "::tsquery AS query) "
        + SELECT_COLUMNS
        + "FROM chunks c JOIN documents d ON d.doc_id = c.doc_id, q "
        + "WHERE c.tenant_id = %s AND c.tsv @@ q.query "
        + "ORDER BY ts_rank_cd(c.tsv, q.query) DESC, c.chunk_id "
        + "LIMIT %s"
    )
    rows = conn.execute(sql, (query, tenant_id, limit)).fetchall()
    return rows_to_hits(rows)


def fuse(
    dense,
    keyword,
    k=RRF_K,
    dense_weight=DENSE_WEIGHT,
    keyword_weight=KEYWORD_WEIGHT,
):
    merged = {}
    for i in range(len(dense)):
        hit = dense[i]
        hit.dense_rank = i + 1
        hit.score = dense_weight / (k + hit.dense_rank)
        merged[hit.chunk_id] = hit
    for i in range(len(keyword)):
        hit = keyword[i]
        rank = i + 1
        share = keyword_weight / (k + rank)
        if hit.chunk_id in merged:
            merged[hit.chunk_id].keyword_rank = rank
            merged[hit.chunk_id].score += share
            continue
        hit.keyword_rank = rank
        hit.score = share
        merged[hit.chunk_id] = hit
    result = list(merged.values())
    result.sort(key=sort_key)
    return result


def sort_key(hit):
    return (-hit.score, hit.chunk_id)


def rows_to_hits(rows):
    hits = []
    for row in rows:
        hit = Hit(
            chunk_id=row[0],
            doc_id=row[1],
            filename=row[2],
            section_path=row[3],
            page_number=row[4],
            is_table=row[5],
            content=row[6],
        )
        hits.append(hit)
    return hits


SELECT_COLUMNS = (
    "SELECT c.chunk_id, c.doc_id, d.filename, c.section_path, "
    "c.page_number, c.is_table, c.content "
)
