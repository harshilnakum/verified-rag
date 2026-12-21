from verified_rag.evidence import gather_evidence, round_robin
from verified_rag.retrieve import STATUS_OK, STATUS_REFUSED, Retrieval
from verified_rag.search import Hit


def make_hit(chunk_id, score):
    return Hit(
        chunk_id=chunk_id,
        doc_id=1,
        filename="a.md",
        section_path="",
        page_number=None,
        is_table=False,
        content="text " + chunk_id,
        rerank_score=score,
    )


def ids(hits):
    result = []
    for hit in hits:
        result.append(hit.chunk_id)
    return result


def test_round_robin_takes_one_from_each_list_in_turn():
    first = [make_hit("a1", 0.9), make_hit("a2", 0.8)]
    second = [make_hit("b1", 0.5), make_hit("b2", 0.4)]
    assert ids(round_robin([first, second], 8)) == ["a1", "b1", "a2", "b2"]


def test_round_robin_stops_at_the_cap():
    first = [make_hit("a1", 0.9), make_hit("a2", 0.8)]
    second = [make_hit("b1", 0.5), make_hit("b2", 0.4)]
    assert ids(round_robin([first, second], 3)) == ["a1", "b1", "a2"]


def test_round_robin_removes_duplicates_and_keeps_the_best_score():
    first = [make_hit("x", 0.4), make_hit("a2", 0.3)]
    second = [make_hit("x", 0.9), make_hit("b2", 0.2)]
    chosen = round_robin([first, second], 8)
    assert ids(chosen) == ["x", "a2", "b2"]
    assert chosen[0].rerank_score == 0.9


def test_a_short_list_does_not_block_the_others():
    first = [make_hit("a1", 0.9)]
    second = [make_hit("b1", 0.5), make_hit("b2", 0.4), make_hit("b3", 0.3)]
    assert ids(round_robin([first, second], 8)) == ["a1", "b1", "b2", "b3"]


def test_one_busy_query_cannot_take_every_slot():
    busy = []
    for i in range(6):
        busy.append(make_hit("a" + str(i), 0.9))
    quiet = [make_hit("b1", 0.3)]
    chosen = ids(round_robin([busy, quiet], 4))
    assert "b1" in chosen
    assert len(chosen) == 4


def test_no_lists_gives_no_hits():
    assert round_robin([], 8) == []


def fake_search(results):
    def search_one(query):
        return results[query]

    return search_one


def test_gather_merges_ok_retrievals():
    results = {
        "q1": Retrieval(STATUS_OK, [make_hit("a1", 0.9)], 0.9, 5),
        "q2": Retrieval(STATUS_OK, [make_hit("b1", 0.6)], 0.6, 5),
    }
    evidence = gather_evidence(fake_search(results), ["q1", "q2"])
    assert evidence.status == STATUS_OK
    assert ids(evidence.hits) == ["a1", "b1"]
    assert evidence.unanswered == []


def test_gather_reports_the_sub_query_with_no_evidence():
    results = {
        "q1": Retrieval(STATUS_OK, [make_hit("a1", 0.9)], 0.9, 5),
        "q2": Retrieval(STATUS_REFUSED, [], 0.05, 5),
    }
    evidence = gather_evidence(fake_search(results), ["q1", "q2"])
    assert evidence.status == STATUS_OK
    assert evidence.unanswered == ["q2"]


def test_gather_refuses_when_every_sub_query_is_empty():
    results = {
        "q1": Retrieval(STATUS_REFUSED, [], 0.0, 0),
        "q2": Retrieval(STATUS_REFUSED, [], 0.1, 3),
    }
    evidence = gather_evidence(fake_search(results), ["q1", "q2"])
    assert evidence.status == STATUS_REFUSED
    assert evidence.hits == []
    assert evidence.unanswered == ["q1", "q2"]
