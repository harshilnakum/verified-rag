import json

import pytest

from finetune.prepare_docs import (
    PrepareError,
    clean_markdown,
    main,
    output_name,
    prepare_folder,
)

PAGE = """---
reviewers:
- someone
title: Init Containers
weight: 40
---

<!-- overview -->
An init container runs before the
{{< glossary_tooltip text="Pod" term_id="pod" >}} starts.
See [the API](/docs/api/) and ![diagram](/img/a.png) for more.

{{< note >}}
Init containers always run to completion.
{{< /note >}}

* Each init container must finish first
* **Failures** are retried.

```yaml
name: hidden
```

| a | b |
| - | - |
| 1 | 2 |

Use <code>kubectl</code> to check.
"""


def test_the_title_becomes_a_heading():
    assert clean_markdown(PAGE).startswith("# Init Containers\n\n")


def test_front_matter_is_removed():
    text = clean_markdown(PAGE)
    assert "reviewers" not in text
    assert "weight" not in text


def test_html_comments_are_removed():
    assert "overview" not in clean_markdown(PAGE)


def test_a_glossary_tooltip_becomes_its_text():
    assert "before the Pod starts" in clean_markdown(PAGE)


def test_other_shortcodes_go_but_their_text_stays():
    text = clean_markdown(PAGE)
    assert "{{" not in text
    assert "Init containers always run to completion." in text


def test_links_keep_their_text_and_images_go():
    text = clean_markdown(PAGE)
    assert "See the API and  for more." in text
    assert "/docs/api/" not in text
    assert "diagram" not in text


def test_code_blocks_are_dropped():
    assert "hidden" not in clean_markdown(PAGE)


def test_table_rows_are_dropped():
    text = clean_markdown(PAGE)
    assert "| a | b |" not in text
    assert "| 1 | 2 |" not in text


def test_bullets_become_sentences():
    text = clean_markdown(PAGE)
    assert "\nEach init container must finish first.\n" in text
    assert "* " not in text


def test_a_bullet_that_already_ends_a_sentence_gets_no_extra_period():
    text = clean_markdown(PAGE)
    assert "Failures are retried.\n" in text
    assert "retried.." not in text


def test_a_bullet_ending_with_a_colon_is_left_alone():
    assert "Steps:\n" in clean_markdown("- Steps:\n")


def test_numbered_lists_lose_their_numbers():
    assert clean_markdown("1. Open it\n2. Close it\n") == "Open it.\nClose it.\n"


def test_html_tags_are_removed():
    assert "Use kubectl to check." in clean_markdown(PAGE)


def test_bold_markers_are_removed():
    assert "**" not in clean_markdown(PAGE)


def test_a_page_without_front_matter_has_no_heading_added():
    assert clean_markdown("Just a sentence.\n") == "Just a sentence.\n"


def test_a_quoted_title_loses_its_quotes():
    text = clean_markdown('---\ntitle: "Quoted"\n---\nBody here.\n')
    assert text.startswith("# Quoted\n")


def test_blank_runs_collapse():
    assert "\n\n\n" not in clean_markdown("a.\n\n\n\n\nb.\n")


def test_a_tilde_fence_is_dropped_too():
    assert "secret" not in clean_markdown("a.\n~~~\nsecret\n~~~\nb.\n")


def test_an_unclosed_fence_drops_the_rest():
    text = clean_markdown("Keep this.\n```\ndrop this\nand this\n")
    assert "Keep this." in text
    assert "drop" not in text


def make_tree(tmp_path):
    root = tmp_path / "src"
    (root / "workloads" / "pods").mkdir(parents=True)
    long_body = "word " * 250
    (root / "workloads" / "pods" / "init.md").write_text(
        "---\ntitle: Init\n---\n" + long_body + "\n"
    )
    (root / "workloads" / "pods" / "short.md").write_text("Too short.\n")
    (root / "workloads" / "_index.md").write_text(long_body)
    return root


def test_output_names_join_the_folders(tmp_path):
    root = make_tree(tmp_path)
    path = root / "workloads" / "pods" / "init.md"
    assert output_name(path, root) == "workloads-pods-init.md"


def test_prepare_keeps_long_pages_and_skips_short_ones(tmp_path):
    root = make_tree(tmp_path)
    kept, skipped = prepare_folder(root, tmp_path / "out")
    assert [item["output"] for item in kept] == ["workloads-pods-init.md"]
    assert skipped == ["workloads/pods/short.md"]
    assert (tmp_path / "out" / "workloads-pods-init.md").exists()


def test_index_pages_are_ignored(tmp_path):
    root = make_tree(tmp_path)
    kept, skipped = prepare_folder(root, tmp_path / "out")
    assert "workloads/_index.md" not in skipped
    assert len(kept) == 1


def test_the_word_limit_can_be_changed(tmp_path):
    root = make_tree(tmp_path)
    kept, _ = prepare_folder(root, tmp_path / "out", min_words=1)
    assert len(kept) == 2


def test_a_missing_folder_is_refused(tmp_path):
    with pytest.raises(PrepareError):
        prepare_folder(tmp_path / "none", tmp_path / "out")


def test_main_writes_the_manifest(tmp_path, capsys):
    root = make_tree(tmp_path)
    manifest = tmp_path / "sources.json"
    code = main(
        ["--src", str(root), "--out", str(tmp_path / "out")]
        + ["--manifest", str(manifest), "--origin", "https://x", "--revision", "abc"]
    )
    assert code == 0
    data = json.loads(manifest.read_text())
    assert data["origin"] == "https://x"
    assert data["revision"] == "abc"
    assert data["license"] == "CC BY 4.0"
    assert data["pages"][0]["source"] == "workloads/pods/init.md"
    assert "kept 1 pages" in capsys.readouterr().out


def test_main_without_a_manifest_writes_none(tmp_path):
    root = make_tree(tmp_path)
    assert main(["--src", str(root), "--out", str(tmp_path / "out")]) == 0
    assert not (tmp_path / "sources.json").exists()


def test_main_reports_a_missing_folder(tmp_path, capsys):
    code = main(["--src", str(tmp_path / "none"), "--out", str(tmp_path / "o")])
    assert code == 2
    assert "not a folder" in capsys.readouterr().err


def test_a_page_with_exactly_the_word_limit_is_kept(tmp_path):
    root = tmp_path / "src"
    root.mkdir()
    (root / "a.md").write_text("word " * 10)
    kept, skipped = prepare_folder(root, tmp_path / "out", min_words=10)
    assert len(kept) == 1
    assert skipped == []


def test_an_empty_bullet_leaves_no_stray_period():
    text = clean_markdown("First one.\n-  \nSecond one.\n")
    assert text == "First one.\n\nSecond one.\n"


def test_a_tilde_fence_is_not_closed_by_a_backtick_fence():
    text = clean_markdown("a.\n~~~\n```\nsecret\n~~~\nafter.\n")
    assert "secret" not in text
    assert "after." in text


def test_wrapped_lines_in_a_paragraph_are_joined():
    text = clean_markdown("This sentence\nwraps here.\n")
    assert text == "This sentence wraps here.\n"


def test_a_heading_stays_on_its_own_line():
    text = clean_markdown("Before text.\n## Head\nAfter text.\n")
    assert text == "Before text.\n## Head\nAfter text.\n"


def test_each_list_item_stays_on_its_own_line():
    text = clean_markdown("Intro:\n* One\n* Two\n")
    assert text == "Intro:\nOne.\nTwo.\n"


def test_a_wrapped_list_item_is_joined_and_gets_one_period():
    text = clean_markdown("* First part\n  second part\n* Next\n")
    assert text == "First part second part.\nNext.\n"


def test_a_paragraph_after_a_list_is_not_joined_to_the_last_item():
    text = clean_markdown("* One\n\nAfter the list.\n")
    assert text == "One.\n\nAfter the list.\n"


def test_a_plain_paragraph_without_an_ending_gets_no_period():
    assert clean_markdown("Plain words here\n") == "Plain words here\n"
