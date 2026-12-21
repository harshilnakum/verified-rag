import argparse
import sys

from evals.metrics import Outcome, evaluate
from evals.questions import (
    QuestionError,
    find_missing_evidence,
    load_corpus,
    load_questions,
)
from verified_rag.db import apply_schema, connect
from verified_rag.embed import Embedder
from verified_rag.ingest import ingest_file
from verified_rag.rerank import Reranker
from verified_rag.retrieve import STATUS_REFUSED, retrieve
from verified_rag.search import dense_search, search

TENANT = "eval"
DEFAULT_K = 5
CONFIGS = ("dense", "hybrid", "hybrid_rerank")


def run_all(conn, embedder, reranker, questions, k=DEFAULT_K):
    scores = {}
    for name in CONFIGS:
        outcomes = run_config(name, conn, embedder, reranker, questions, k)
        can_refuse = name == "hybrid_rerank"
        scores[name] = evaluate(questions, outcomes, k, can_refuse)
    return scores


def run_config(name, conn, embedder, reranker, questions, k):
    outcomes = {}
    for question in questions:
        if name == "dense":
            vector = embedder.embed_query(question.text)
            hits = dense_search(conn, TENANT, vector, k)
            outcomes[question.id] = Outcome(texts_of(hits))
        elif name == "hybrid":
            hits = search(conn, embedder, TENANT, question.text, top_k=k)
            outcomes[question.id] = Outcome(texts_of(hits))
        else:
            result = retrieve(conn, embedder, reranker, TENANT, question.text)
            refused = result.status == STATUS_REFUSED
            outcomes[question.id] = Outcome(texts_of(result.hits), refused)
    return outcomes


def texts_of(hits):
    texts = []
    for hit in hits:
        texts.append(hit.content)
    return texts


def prepare_corpus(conn, embedder, corpus):
    conn.execute("DELETE FROM documents WHERE tenant_id = %s", (TENANT,))
    chunks = 0
    for name, data in corpus.items():
        result = ingest_file(conn, embedder, TENANT, name, data)
        chunks += result.chunks
    return chunks


def format_report(scores, questions, chunks):
    kinds = {"single_hop": 0, "multi_hop": 0, "unanswerable": 0}
    for question in questions:
        kinds[question.kind] += 1
    k = scores[CONFIGS[0]]["k"]
    lines = []
    lines.append("# Retrieval results")
    lines.append("")
    lines.append(
        "Questions: "
        + str(kinds["single_hop"])
        + " single-hop, "
        + str(kinds["multi_hop"])
        + " multi-hop, "
        + str(kinds["unanswerable"])
        + " unanswerable. Chunks indexed: "
        + str(chunks)
        + "."
    )
    lines.append("")
    head = "| config | recall@" + str(k) + " single-hop | recall@" + str(k)
    head += " multi-hop | recall@" + str(k) + " all | refusal accuracy |"
    head += " false refusal rate |"
    lines.append(head)
    lines.append("|---|---|---|---|---|---|")
    for name in CONFIGS:
        row = scores[name]
        cells = [
            name,
            percent(row["recall_single_hop"]),
            percent(row["recall_multi_hop"]),
            percent(row["recall_all"]),
            percent(row["refusal_accuracy"]),
            percent(row["false_refusal_rate"]),
        ]
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")
    return "\n".join(lines)


def percent(value):
    if value is None:
        return "n/a"
    return str(round(value * 100, 1)) + "%"


def main(argv=None, embedder=None, reranker=None):
    parser = argparse.ArgumentParser(prog="run_retrieval")
    parser.add_argument("--corpus", default="evals/corpus")
    parser.add_argument("--questions", default="evals/questions.jsonl")
    parser.add_argument("--database-url")
    parser.add_argument("--k", type=int, default=DEFAULT_K)
    parser.add_argument("--out")
    args = parser.parse_args(argv)
    try:
        questions = load_questions(args.questions)
        corpus = load_corpus(args.corpus)
    except (OSError, QuestionError) as error:
        print(error, file=sys.stderr)
        return 2
    missing = find_missing_evidence(questions, corpus)
    if len(missing) > 0:
        for question_id, phrase in missing:
            print(
                "evidence not in corpus: " + question_id + ": " + phrase,
                file=sys.stderr,
            )
        return 2
    if embedder is None:
        embedder = Embedder()
    if reranker is None:
        reranker = Reranker()
    conn = connect(args.database_url)
    try:
        apply_schema(conn)
        chunks = prepare_corpus(conn, embedder, corpus)
        scores = run_all(conn, embedder, reranker, questions, args.k)
    finally:
        conn.close()
    report = format_report(scores, questions, chunks)
    print(report)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as handle:
            handle.write(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
