
import pytest

from preprocessing.tokenization import (
    TokenInfo,
    load_nlp,
    tokenize_and_lemmatize,
)


def test_load_french_model():
    nlp = load_nlp("fr")
    assert nlp is not None


def test_load_english_model():
    nlp = load_nlp("en")
    assert nlp is not None


def test_invalid_language_raises_value_error():
    with pytest.raises(ValueError):
        load_nlp("ar")


def test_non_string_input_raises_type_error():
    with pytest.raises(TypeError):
        tokenize_and_lemmatize(None, "fr")


def test_tokenization_returns_token_info():
    result = tokenize_and_lemmatize(
        "Les développeurs utilisent Python.",
        "fr",
    )

    assert len(result) > 0
    assert all(isinstance(token, TokenInfo) for token in result)


def test_tokens_have_three_representations():
    result = tokenize_and_lemmatize("Python", "en")

    token = result[0]

    assert token.original == "Python"
    assert token.surface == "python"
    assert token.lemma == "python"


def test_technical_terms_are_preserved():
    text = "Python, C++, C#, .NET, Node.js et scikit-learn."

    result = tokenize_and_lemmatize(text, "fr")

    original_tokens = [token.original for token in result]

    for term in ["C++", "C#", ".NET", "Node.js", "scikit-learn"]:
        assert term in original_tokens


def test_empty_text_returns_empty_list():
    result = tokenize_and_lemmatize("", "fr")

    assert result == []
