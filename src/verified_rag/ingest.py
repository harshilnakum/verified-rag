from dataclasses import dataclass

from verified_rag.chunk import chunk_blocks, chunk_document
from verified_rag.parse import detect_format
from verified_rag.pdf import parse_pdf
from verified_rag.store import checksum_of, find_document, save_document


class IngestError(Exception):
    pass


@dataclass
class IngestResult:
    doc_id: int
    chunks: int
    tables: int
    duplicate: bool


def ingest_file(conn, embedder, tenant_id, filename, data):
    fmt = detect_format(filename)
    checksum = checksum_of(data)
    existing = find_document(conn, tenant_id, checksum)
    if existing is not None:
        return IngestResult(existing, 0, 0, True)
    chunks = make_chunks(filename, fmt, data)
    if len(chunks) == 0:
        raise IngestError("no text found in " + filename)
    texts = []
    tables = 0
    for chunk in chunks:
        texts.append(chunk.with_path())
        if chunk.is_table:
            tables += 1
    vectors = embedder.embed_documents(texts)
    doc_id = save_document(conn, tenant_id, filename, fmt, checksum, chunks, vectors)
    return IngestResult(doc_id, len(chunks), tables, False)


def make_chunks(filename, fmt, data):
    if fmt == "pdf":
        try:
            blocks = parse_pdf(data)
        except Exception as error:
            raise IngestError("cannot read PDF: " + filename) from error
        return chunk_blocks(blocks, filename)
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as error:
        raise IngestError("file is not valid UTF-8: " + filename) from error
    return chunk_document(text, fmt, filename)
