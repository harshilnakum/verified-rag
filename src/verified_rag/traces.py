from psycopg.types.json import Jsonb

STATUS_ERROR = "ERROR"


def save_trace(conn, tenant_id, question, status, answer, recorder, result=None):
    retries = 0
    llm_requests = 0
    if result is not None:
        retries = result.retries
        llm_requests = result.llm_requests
    row = conn.execute(
        "INSERT INTO query_traces "
        "(tenant_id, question, status, answer, steps, retries, "
        "llm_requests, duration_ms) "
        "VALUES (%s, %s, %s, %s, %s, %s, %s, %s) RETURNING trace_id",
        (
            tenant_id,
            question,
            status,
            answer,
            Jsonb(recorder.steps),
            retries,
            llm_requests,
            recorder.elapsed_ms(),
        ),
    ).fetchone()
    return row[0]


def load_trace(conn, tenant_id, trace_id):
    row = conn.execute(
        "SELECT trace_id, question, status, answer, steps, retries, "
        "llm_requests, duration_ms, created_at "
        "FROM query_traces WHERE tenant_id = %s AND trace_id = %s",
        (tenant_id, trace_id),
    ).fetchone()
    if row is None:
        return None
    return {
        "trace_id": row[0],
        "question": row[1],
        "status": row[2],
        "answer": row[3],
        "steps": row[4],
        "retries": row[5],
        "llm_requests": row[6],
        "duration_ms": row[7],
        "created_at": row[8].isoformat(),
    }
