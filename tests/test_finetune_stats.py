import json

import pytest

from finetune import stats


def make_row(label, group, claim, passage, reason, source="synthetic"):
    prompt = "Passages:\n" + passage + "\n\nClaim: " + claim
    answer = json.dumps({"label": label, "reason": reason})
    return {
        "id": group + "_" + label,
        "source": source,
        "group": group,
        "label": label,
        "messages": [
            {"role": "system", "content": "s"},
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": answer},
        ],
    }


def write_split(folder, name, rows):
    lines = []
    for row in rows:
        lines.append(json.dumps(row))
    (folder / (name + ".jsonl")).write_text("\n".join(lines) + "\n")


def make_folder(tmp_path):
    train = [
        make_row(
            "SUPPORTED",
            "doc-a_c0",
            "One two three.",
            "a b c d",
            "The passage states it.",
        ),
        make_row(
            "CONTRADICTED",
            "doc-a_c0",
            "One two.",
            "a b c d",
            "The passage says 3, not 2.",
        ),
        make_row(
            "UNSUPPORTED", "doc-b_c1", "One.", "a b", "The passage does not say it."
        ),
    ]
    val = [
        make_row("SUPPORTED", "doc-c_c0", "Val claim.", "x y", "The passage states it.")
    ]
    test = [
        make_row(
            "SUPPORTED", "doc-d_c0", "Test claim.", "x y", "The passage states it."
        )
    ]
    write_split(tmp_path, "train", train)
    write_split(tmp_path, "val", val)
    write_split(tmp_path, "test", test)
    return tmp_path


def test_split_prompt_returns_claim_and_passages():
    prompt = "Passages:\nfirst passage\n\nClaim: The claim."
    claim, passages = stats.split_prompt(prompt)
    assert claim == "The claim."
    assert passages.strip() == "first passage"


def test_split_prompt_uses_the_last_claim_line():
    prompt = "Passages:\nline\nClaim: inside the passage\n\nClaim: real"
    claim, passages = stats.split_prompt(prompt)
    assert claim == "real"
    assert "inside the passage" in passages


def test_split_prompt_without_a_claim_raises():
    with pytest.raises(stats.StatsError):
        stats.split_prompt("Passages:\nnothing")


def test_read_answer_parses_the_assistant_message():
    row = make_row("SUPPORTED", "g", "c", "p", "why")
    assert stats.read_answer(row) == {"label": "SUPPORTED", "reason": "why"}


def test_read_answer_raises_on_a_broken_row():
    with pytest.raises(stats.StatsError):
        stats.read_answer({"messages": []})
    row = make_row("SUPPORTED", "g", "c", "p", "why")
    row["messages"][2]["content"] = "not json"
    with pytest.raises(stats.StatsError):
        stats.read_answer(row)


@pytest.mark.parametrize(
    "reason,kind",
    [
        ("The passage states it.", "states it"),
        ("The passage does not say this.", "added detail"),
        ("The passage does not cover it.", "unrelated sentence"),
        ("The passage says the opposite.", "negation"),
        ("The passage names A, not B.", "entity"),
        ("The passage gives the year 2020.", "year"),
        ("The passage says 3, not 2.", "number or month"),
        ("Something else.", "other"),
    ],
)
def test_reason_kind(reason, kind):
    assert stats.reason_kind(reason) == kind


def test_percentile_picks_nearest_rank():
    values = [1, 2, 3, 4, 5]
    assert stats.percentile(values, 0.0) == 1
    assert stats.percentile(values, 0.5) == 3
    assert stats.percentile(values, 1.0) == 5
    assert stats.percentile([], 0.5) == 0
    assert stats.percentile([9, 1], 1.0) == 9


def test_mean_handles_empty_and_normal():
    assert stats.mean([]) == 0.0
    assert stats.mean([1, 2, 6]) == 3.0


def test_summarize_reports_four_numbers():
    result = stats.summarize([1, 2, 3, 4, 100])
    assert result == {"mean": 22.0, "median": 3, "p95": 100, "max": 100}


def test_top_items_sorts_by_count_then_name():
    counts = {"b": 2, "a": 2, "c": 5, "d": 1}
    assert stats.top_items(counts, 3) == [["c", 5], ["a", 2], ["b", 2]]


def test_read_rows_skips_blank_lines_and_reports_bad_json(tmp_path):
    good = tmp_path / "good.jsonl"
    good.write_text('{"a": 1}\n\n{"a": 2}\n')
    assert stats.read_rows(good) == [{"a": 1}, {"a": 2}]
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"a": 1}\nnot json\n')
    with pytest.raises(stats.StatsError) as error:
        stats.read_rows(bad)
    assert "line 2" in str(error.value)


def test_describe_split_counts_everything():
    rows = [
        make_row(
            "SUPPORTED",
            "doc-a_c0",
            "One two three.",
            "a b c d",
            "The passage states it.",
        ),
        make_row(
            "CONTRADICTED",
            "doc-a_c1",
            "One two.",
            "a b c d",
            "The passage says 3, not 2.",
        ),
        make_row(
            "UNSUPPORTED", "doc-b_c0", "One.", "a b", "The passage does not say it."
        ),
    ]
    part = stats.describe_split(rows)
    assert part["examples"] == 3
    assert part["labels"] == {"CONTRADICTED": 1, "SUPPORTED": 1, "UNSUPPORTED": 1}
    assert part["sources"] == {"synthetic": 3}
    assert part["groups"] == 3
    assert part["documents"] == 2
    assert part["top_documents"] == [["doc-a", 2], ["doc-b", 1]]
    assert part["reasons"]["states it"] == 1
    assert part["reasons"]["number or month"] == 1
    assert part["reasons"]["added detail"] == 1
    assert part["claim_words"]["max"] == 3
    assert part["passage_words"]["max"] == 4
    assert part["tokens_per_example"] == round((2 + 3.3333333) * 1.4)


def test_build_stats_counts_overlaps(tmp_path):
    folder = make_folder(tmp_path)
    result = stats.build_stats(folder)
    assert result["checks"] == {
        "groups_in_two_splits": 0,
        "claims_in_two_splits": 0,
    }
    assert "group_ids" not in result["splits"]["train"]
    assert result["splits"]["train"]["examples"] == 3


def test_build_stats_flags_a_group_and_a_claim_in_two_splits(tmp_path):
    folder = make_folder(tmp_path)
    shared = [
        make_row(
            "SUPPORTED", "doc-a_c0", "One two three.", "x", "The passage states it."
        )
    ]
    write_split(folder, "test", shared)
    result = stats.build_stats(folder)
    assert result["checks"]["groups_in_two_splits"] == 1
    assert result["checks"]["claims_in_two_splits"] == 1


def test_build_stats_claim_overlap_ignores_case(tmp_path):
    folder = make_folder(tmp_path)
    shared = [
        make_row(
            "SUPPORTED", "doc-z_c0", "ONE TWO THREE.", "x", "The passage states it."
        )
    ]
    write_split(folder, "val", shared)
    result = stats.build_stats(folder)
    assert result["checks"]["claims_in_two_splits"] == 1


def test_build_stats_needs_all_three_files(tmp_path):
    folder = make_folder(tmp_path)
    (folder / "val.jsonl").unlink()
    with pytest.raises(stats.StatsError):
        stats.build_stats(folder)


def test_render_markdown_has_a_row_per_split_and_the_checks(tmp_path):
    result = stats.build_stats(make_folder(tmp_path))
    text = stats.render_markdown(result)
    assert text.startswith("# Verifier dataset statistics")
    assert "| train | 3 | 2 | 2 | about " in text
    assert "| val | 1 | 1 | 1 | about " in text
    assert "Labels: CONTRADICTED 1, SUPPORTED 1, UNSUPPORTED 1" in text
    assert "Largest documents: doc-a 2, doc-b 1" in text
    assert "- groups in two splits: 0" in text
    assert "- claims in two splits: 0" in text
    assert text.endswith("\n")


def test_words_text_and_pairs_text():
    summary = {"mean": 1.5, "median": 2, "p95": 3, "max": 4}
    assert stats.words_text(summary) == "mean 1.5, median 2, p95 3, max 4"
    assert stats.pairs_text({"a": 1, "b": 2}) == "a 1, b 2"


def test_main_writes_markdown_and_json(tmp_path, capsys):
    folder = make_folder(tmp_path)
    out = tmp_path / "stats.md"
    data = tmp_path / "stats.json"
    code = stats.main(["--dir", str(folder), "--out", str(out), "--json", str(data)])
    assert code == 0
    assert out.read_text().startswith("# Verifier dataset statistics")
    loaded = json.loads(data.read_text())
    assert loaded["splits"]["val"]["examples"] == 1
    assert "Verifier dataset statistics" in capsys.readouterr().out


def test_main_returns_two_when_a_file_is_missing(tmp_path, capsys):
    code = stats.main(["--dir", str(tmp_path)])
    assert code == 2
    assert "missing" in capsys.readouterr().err
