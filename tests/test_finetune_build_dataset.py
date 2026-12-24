import json

import pytest

from finetune.build_dataset import (
    BuildError,
    balance_labels,
    balance_splits,
    check_disjoint,
    main,
    split_groups,
)
from finetune.example import Example, Passage

REFUNDS = "\n\n".join(
    [
        "# Acme Refunds",
        "## Annual plans",
        "An annual plan can be refunded in full within 30 days of purchase. "
        "After that the plan stays active until the end of the year and no "
        "money is returned to the customer.",
        "## Monthly plans",
        "Monthly plans are not refunded once the billing date has passed in "
        "Berlin. A customer who cancels keeps access until the end of the "
        "paid month.",
    ]
)

EVAL_DOC = "\n\n".join(
    [
        "# Orbit Backups",
        "## Schedule",
        "Backups of every customer database run each night at two in the "
        "morning and are kept for thirty five days before they are deleted.",
    ]
)

TRAIN_DOC = "\n\n".join(
    [
        "# Acme Backups",
        "## Schedule",
        "Backups of every customer database run each night at two in the "
        "morning and are kept for thirty five days before they are deleted.",
        "## Restores",
        "A restore request is handled by the support team within one "
        "working day and the customer gets a message when it is done.",
    ]
)


def make(example_id, group, label):
    passage = Passage("p", "p.md", "P", "Some passage text for the test.")
    claim = "Claim number " + example_id + " is here."
    return Example(example_id, "synthetic", group, label, claim, "r", [passage])


def many(groups, per_group):
    items = []
    for number in range(groups):
        group = "g" + str(number).zfill(3)
        for part in range(per_group):
            label = ("SUPPORTED", "UNSUPPORTED", "CONTRADICTED")[part % 3]
            name = group + "-" + str(part)
            items.append(make(name, group, label))
    return items


def test_balance_gives_every_label_the_same_count():
    items = many(10, 3)
    items = items[:-1]
    kept = balance_labels(items, 1)
    labels = [item.label for item in kept]
    assert labels.count("SUPPORTED") == 9
    assert labels.count("UNSUPPORTED") == 9
    assert labels.count("CONTRADICTED") == 9


def test_balance_is_deterministic_and_seeded():
    items = many(30, 3)
    once = [item.example_id for item in balance_labels(items[:-2], 1)]
    twice = [item.example_id for item in balance_labels(items[:-2], 1)]
    other = [item.example_id for item in balance_labels(items[:-2], 2)]
    assert once == twice
    assert once != other


def test_balance_needs_all_three_labels():
    items = [item for item in many(5, 3) if item.label != "CONTRADICTED"]
    assert balance_labels(items, 1) == []
    assert balance_labels([], 1) == []


def test_balance_can_cap_each_label():
    kept = balance_labels(many(10, 3), 1, cap=4)
    labels = [item.label for item in kept]
    assert len(kept) == 12
    assert labels.count("SUPPORTED") == 4


def test_balance_splits_caps_each_split_by_its_size():
    items = many(30, 3)
    sizes = {"train": 30, "val": 9, "test": 6}
    placed = {"train": items[:60], "val": items[60:75], "test": items[75:]}
    result = balance_splits(placed, sizes, 1)
    assert len(result["train"]) == 30
    assert len(result["val"]) == 9
    assert len(result["test"]) == 6


def test_a_group_never_lands_in_two_splits():
    items = many(150, 3)
    sizes = {"train": 200, "val": 50, "test": 50}
    placed = split_groups(items, sizes, 1)
    check_disjoint(placed)
    assert abs(len(placed["train"]) - 300) <= 3
    assert abs(len(placed["val"]) - 75) <= 3
    assert abs(len(placed["test"]) - 75) <= 3
    assert sum(len(placed[name]) for name in placed) == 450
    seen = set()
    for split in placed:
        for item in placed[split]:
            assert item.example_id not in seen
            seen.add(item.example_id)


def test_the_split_is_the_same_for_the_same_seed():
    items = many(60, 3)
    sizes = {"train": 120, "val": 30, "test": 30}
    first = split_groups(items, sizes, 7)
    second = split_groups(items, sizes, 7)
    third = split_groups(items, sizes, 8)
    ids = [item.example_id for item in first["val"]]
    assert ids == [item.example_id for item in second["val"]]
    assert ids != [item.example_id for item in third["val"]]


def test_sizes_that_add_to_zero_are_an_error():
    sizes = {"train": 0, "val": 0, "test": 0}
    with pytest.raises(BuildError):
        split_groups(many(2, 3), sizes, 1)


def test_a_split_with_size_zero_stays_empty():
    sizes = {"train": 10, "val": 0, "test": 10}
    placed = split_groups(many(20, 3), sizes, 1)
    assert placed["val"] == []
    assert len(placed["train"]) == 30


def test_check_disjoint_catches_a_shared_group():
    placed = {
        "train": [make("a", "g1", "SUPPORTED")],
        "val": [make("b", "g1", "SUPPORTED")],
        "test": [],
    }
    with pytest.raises(BuildError):
        check_disjoint(placed)


THINGS = (
    ("billing", "invoice", "Dublin", "Monday"),
    ("search", "index", "Oslo", "Friday"),
    ("mailer", "message", "Lisbon", "Tuesday"),
    ("gateway", "request", "Vienna", "Sunday"),
    ("storage", "object", "Prague", "Wednesday"),
    ("reports", "export", "Madrid", "Thursday"),
    ("alerts", "pager", "Warsaw", "Saturday"),
    ("auth", "session", "Zurich", "Monday"),
    ("queue", "job", "Athens", "Friday"),
    ("cache", "entry", "Rome", "Tuesday"),
    ("audit", "record", "Paris", "Sunday"),
    ("sync", "device", "Berlin", "Wednesday"),
    ("render", "image", "Milan", "Thursday"),
    ("feeds", "update", "Seoul", "Saturday"),
    ("vault", "secret", "Tokyo", "Monday"),
    ("status", "check", "Cairo", "Friday"),
)


def make_big_doc(number, thing):
    name, item, city, day = thing
    first = (
        "The "
        + name
        + " service in "
        + city
        + " keeps "
        + str(number + 3)
        + " copies of every "
        + item
        + " and checks each copy every "
        + day
        + " morning before the team starts work."
    )
    second = (
        "When a "
        + item
        + " fails the check in "
        + city
        + " the "
        + name
        + " owners get a message and fix it within "
        + str(number + 2)
        + " hours."
    )
    return "# " + name.title() + "\n\n## Rules\n\n" + first + " " + second


@pytest.fixture
def folders(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "refunds.md").write_text(REFUNDS)
    (docs / "backups.md").write_text(TRAIN_DOC)
    for number in range(len(THINGS)):
        text = make_big_doc(number, THINGS[number])
        (docs / ("thing" + str(number) + ".md")).write_text(text)
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "backups.md").write_text(EVAL_DOC)
    return tmp_path, docs, corpus


def run(folders, extra=None):
    tmp_path, docs, corpus = folders
    out = tmp_path / "out"
    argv = [
        "--docs", str(docs),
        "--eval-corpus", str(corpus),
        "--out", str(out),
        "--train", "30",
        "--val", "6",
        "--test", "6",
    ]  # fmt: skip
    code = main(argv + (extra or []))
    return code, out


def read_rows(path):
    text = path.read_text()
    return [json.loads(line) for line in text.splitlines()]


def test_the_cli_writes_three_splits_and_stats(folders):
    code, out = run(folders)
    assert code == 0
    train = read_rows(out / "train.jsonl")
    val = read_rows(out / "val.jsonl")
    test = read_rows(out / "test.jsonl")
    assert len(train) > 0
    assert len(val) > 0
    assert len(test) > 0
    stats = json.loads((out / "stats.json").read_text())
    assert stats["splits"]["train"]["examples"] == len(train)
    assert stats["leaks_removed"] > 0
    train_groups = {row["group"] for row in train}
    val_groups = {row["group"] for row in val}
    test_groups = {row["group"] for row in test}
    assert train_groups.isdisjoint(val_groups)
    assert train_groups.isdisjoint(test_groups)
    assert val_groups.isdisjoint(test_groups)


def test_no_row_copies_the_eval_corpus(folders):
    code, out = run(folders)
    assert code == 0
    for name in ("train", "val", "test"):
        for row in read_rows(out / (name + ".jsonl")):
            prompt = row["messages"][1]["content"]
            assert "kept for thirty five days" not in prompt


def test_the_same_seed_gives_the_same_files(folders):
    code, out = run(folders)
    first = (out / "train.jsonl").read_text()
    code, out = run(folders)
    assert code == 0
    assert (out / "train.jsonl").read_text() == first


def test_labels_are_balanced_in_the_output(folders):
    code, out = run(folders)
    stats = json.loads((out / "stats.json").read_text())
    labels = stats["splits"]["train"]["labels"]
    assert len(labels) == 3
    assert len(set(labels.values())) == 1


def test_public_files_are_mixed_in(folders):
    tmp_path = folders[0]
    anli = tmp_path / "anli.jsonl"
    rows = []
    for number in range(30):
        label = ("e", "n", "c")[number % 3]
        premise = (
            "Premise number " + str(number) + " talks about topic " + str(number * 7)
        )
        rows.append(
            {"premise": premise, "hypothesis": "Claim " + str(number), "label": label}
        )
    anli.write_text("\n".join(json.dumps(row) for row in rows))
    code, out = run(folders, ["--anli", str(anli)])
    assert code == 0
    stats = json.loads((out / "stats.json").read_text())
    assert "anli" in stats["before_cleaning"]["sources"]


def test_bad_inputs_exit_with_two(folders, capsys):
    tmp_path, docs, corpus = folders
    out = tmp_path / "out"
    code = main(
        [
            "--docs",
            str(tmp_path / "missing"),
            "--eval-corpus",
            str(corpus),
            "--out",
            str(out),
        ]
    )
    assert code == 2
    assert "not a folder" in capsys.readouterr().err
    code = main(["--eval-corpus", str(corpus), "--out", str(out)])
    assert code == 2
    assert "no examples" in capsys.readouterr().err


def test_copied_documents_are_deduplicated_by_the_cli(folders):
    tmp_path, docs, corpus = folders
    (docs / "thing0_copy.md").write_text(make_big_doc(0, THINGS[0]))
    code, out = run(folders)
    assert code == 0
    stats = json.loads((out / "stats.json").read_text())
    assert stats["exact_duplicates_removed"] > 0
    for name in ("train", "val", "test"):
        for row in read_rows(out / (name + ".jsonl")):
            if row["group"].startswith("thing0_copy"):
                assert row["label"] != "SUPPORTED"


def test_an_empty_split_writes_an_empty_file(folders):
    code, out = run(folders, ["--val", "0"])
    assert code == 0
    assert (out / "val.jsonl").read_text() == ""
    assert (out / "train.jsonl").read_text().endswith("\n")


def test_a_small_split_is_filled_in_proportion():
    items = many(300, 3)
    sizes = {"train": 900, "val": 50, "test": 50}
    placed = split_groups(items, sizes, 1)
    assert abs(len(placed["val"]) - 45) <= 3
    assert abs(len(placed["test"]) - 45) <= 3
