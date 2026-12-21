from verified_rag.claims import (
    INVALID_CITATION,
    NO_CITATION,
    extract_claims,
    split_sentences,
    strip_invalid_tags,
)

VALID = ["abc", "def", "ghi"]


def texts(claims):
    result = []
    for claim in claims:
        result.append(claim.text)
    return result


def test_two_sentences_with_citations_before_the_period():
    draft = "Refunds last 30 days [abc]. Support is open daily [def]."
    claims = extract_claims(draft, VALID)
    assert texts(claims) == [
        "Refunds last 30 days.",
        "Support is open daily.",
    ]
    assert claims[0].chunk_ids == ["abc"]
    assert claims[1].chunk_ids == ["def"]
    assert claims[0].checkable is True


def test_citation_after_the_period_stays_with_its_sentence():
    claims = extract_claims("Refunds last 30 days. [abc] Support is open. [def]", VALID)
    assert texts(claims) == ["Refunds last 30 days.", "Support is open."]
    assert claims[0].chunk_ids == ["abc"]
    assert claims[1].chunk_ids == ["def"]


def test_two_tags_on_one_sentence():
    claims = extract_claims("Both plans allow refunds [abc][def].", VALID)
    assert len(claims) == 1
    assert claims[0].chunk_ids == ["abc", "def"]


def test_comma_separated_tag_is_read():
    claims = extract_claims("Both plans allow refunds [abc, def].", VALID)
    assert claims[0].chunk_ids == ["abc", "def"]
    assert claims[0].text == "Both plans allow refunds."


def test_repeated_id_is_listed_once():
    claims = extract_claims("A fact [abc][abc].", VALID)
    assert claims[0].chunk_ids == ["abc"]


def test_sentence_without_a_tag_is_not_checkable():
    claims = extract_claims("Refunds last 30 days.", VALID)
    assert claims[0].reason == NO_CITATION
    assert claims[0].checkable is False
    assert claims[0].chunk_ids == []


def test_unknown_id_makes_the_claim_unsupported():
    claims = extract_claims("Refunds last 30 days [zzz].", VALID)
    assert claims[0].reason == INVALID_CITATION
    assert claims[0].invalid_ids == ["zzz"]
    assert claims[0].chunk_ids == []


def test_one_good_id_keeps_the_claim_checkable():
    claims = extract_claims("Refunds last 30 days [abc][zzz].", VALID)
    assert claims[0].checkable is True
    assert claims[0].chunk_ids == ["abc"]
    assert claims[0].invalid_ids == ["zzz"]


def test_decimals_do_not_split_a_sentence():
    claims = extract_claims("The fee is $2.5 million [abc]. It rose 3.1% [def].", VALID)
    assert texts(claims) == ["The fee is $2.5 million.", "It rose 3.1%."]


def test_abbreviations_do_not_split_a_sentence():
    draft = "Acme Inc. Ltd. sells to the U.S. market [abc]. "
    draft += "Dr. Lee agrees, e.g. today [def]."
    claims = extract_claims(draft, VALID)
    assert len(claims) == 2
    assert claims[0].chunk_ids == ["abc"]
    assert claims[1].chunk_ids == ["def"]


def test_initials_do_not_split_a_sentence():
    claims = extract_claims("J. Smith signed the deal [abc].", VALID)
    assert len(claims) == 1


def test_question_and_exclamation_marks_split():
    sentences = split_sentences("Is it true? Yes! It is.")
    assert sentences == ["Is it true?", "Yes!", "It is."]


def test_lowercase_after_a_period_does_not_split():
    assert len(split_sentences("The version is v1.2 and later.")) == 1
    assert len(split_sentences("See sec. five for details.")) == 1


def test_bullets_and_numbers_become_separate_claims():
    draft = "- First fact [abc]\n- Second fact [def]\n1. Third fact [ghi]"
    claims = extract_claims(draft, VALID)
    assert texts(claims) == ["First fact", "Second fact", "Third fact"]


def test_blank_lines_and_newlines_are_ignored():
    draft = "First fact [abc].\n\nSecond fact [def]."
    assert len(extract_claims(draft, VALID)) == 2


def test_text_without_final_period_is_one_claim():
    claims = extract_claims("A fact without a period [abc]", VALID)
    assert texts(claims) == ["A fact without a period"]


def test_a_tag_only_line_is_not_a_claim():
    assert extract_claims("[abc]", VALID) == []
    assert extract_claims("   ", VALID) == []
    assert extract_claims("", VALID) == []


def test_claims_are_numbered_from_one():
    claims = extract_claims("One [abc]. Two [def]. Three [ghi].", VALID)
    assert [c.index for c in claims] == [1, 2, 3]


def test_closing_quote_stays_in_its_sentence():
    claims = extract_claims('The memo says "ship it" [abc]. Next step [def].', VALID)
    assert len(claims) == 2


def test_strip_invalid_tags_keeps_valid_ones():
    text = "A [abc]. B [zzz]. C [abc, zzz, def]."
    assert strip_invalid_tags(text, VALID) == "A [abc]. B . C [abc, def]."


def test_strip_invalid_tags_leaves_text_without_tags():
    assert strip_invalid_tags("Nothing here.", VALID) == "Nothing here."
