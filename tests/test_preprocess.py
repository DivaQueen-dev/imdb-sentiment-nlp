from src.preprocess import clean_text, expand_contractions, handle_negation, tokenize


def test_lowercase_and_punctuation():
    assert clean_text("GREAT Acting!!!") == "great acting"


def test_html_tags_removed():
    assert "br" not in clean_text("Loved it.<br /><br />Amazing cast.")


def test_urls_removed():
    assert "http" not in clean_text("Review at https://example.com was great")


def test_contractions_expanded():
    assert expand_contractions("don't") == "do not"
    assert expand_contractions("won't") == "will not"


def test_negation_handling():
    assert clean_text("This was not good") == "not_good"
    assert handle_negation(["not", "good", "acting", "plot"]) == ["not_good", "not_acting", "plot"]


def test_negation_stops_at_punctuation():
    assert clean_text("Not bad. The acting was great") == "not_bad acting great"


def test_negation_from_contraction():
    assert "not_like" in clean_text("I didn't like it")


def test_stopwords_removed():
    assert clean_text("the and of a") == ""


def test_empty_and_non_string():
    assert clean_text("") == ""
    assert clean_text(None) == ""
    assert tokenize("!!!") == []
