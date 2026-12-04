
import pytest

from extraction.candidate_generation import (
    CandidateNgram,
    generate_candidate_ngrams,
)


def test_generates_unigrams():
    result = generate_candidate_ngrams(
        "Python est un langage.",
        "fr",
        min_n=1,
        max_n=1,
    )

    assert any(candidate.text == "Python" for candidate in result)


def test_generates_bigrams():
    result = generate_candidate_ngrams(
        "machine learning",
        "en",
        min_n=2,
        max_n=2,
    )

    assert any(
        candidate.lemma == "machine learning"
        for candidate in result
    )


def test_generates_ngrams_up_to_four_tokens():
    result = generate_candidate_ngrams(
        "développement de logiciels informatiques",
        "fr",
        min_n=4,
        max_n=4,
    )

    assert any(isinstance(item, CandidateNgram) for item in result)


def test_removes_duplicates():
    result = generate_candidate_ngrams(
        "Python et Python",
        "fr",
        min_n=1,
        max_n=1,
    )

    lemmas = [candidate.lemma for candidate in result]
    assert len(lemmas) == len(set(lemmas))


def test_rejects_only_stopwords():
    result = generate_candidate_ngrams(
        "the and or",
        "en",
        min_n=1,
        max_n=3,
    )

    assert result == []


def test_invalid_text_type():
    with pytest.raises(TypeError):
        generate_candidate_ngrams(None, "fr")


def test_invalid_ngram_range():
    with pytest.raises(ValueError):
        generate_candidate_ngrams(
            "Python",
            "en",
            min_n=4,
            max_n=2,
        )
