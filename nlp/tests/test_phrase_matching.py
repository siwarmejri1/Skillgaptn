
import pytest

from extraction.phrase_matching import extract_exact_matches
from extraction.reference_loader import SkillReference


@pytest.fixture
def references():
    return [
        SkillReference(
            skill_id="SK003",
            canonical_label="Python",
            aliases=("Python programming", "Programmation Python"),
        ),
        SkillReference(
            skill_id="SK004",
            canonical_label="SQL",
            aliases=("Structured Query Language",),
        ),
        SkillReference(
            skill_id="SK009",
            canonical_label="Power BI",
            aliases=("Microsoft Power BI",),
        ),
    ]


def test_detecte_competence_exacte(references):
    results = extract_exact_matches(
        "Nous recherchons un développeur maîtrisant Python.",
        "fr",
        references,
    )

    assert any(match.skill_id == "SK003" for match in results)


def test_detecte_alias(references):
    results = extract_exact_matches(
        "Expérience en Programmation Python.",
        "fr",
        references,
    )

    assert any(
        match.skill_id == "SK003"
        and match.matched_text == "Programmation Python"
        for match in results
    )


def test_recherche_insensible_a_la_casse(references):
    results = extract_exact_matches(
        "Maîtrise de python et SQL.",
        "fr",
        references,
    )

    detected_ids = {match.skill_id for match in results}

    assert "SK003" in detected_ids
    assert "SK004" in detected_ids


def test_detecte_competence_en_anglais(references):
    results = extract_exact_matches(
        "Experience with Power BI.",
        "en",
        references,
    )

    assert any(match.skill_id == "SK009" for match in results)


def test_retourne_positions_correctes(references):
    text = "Maîtrise de Python."
    results = extract_exact_matches(text, "fr", references)

    python_match = next(
        match for match in results if match.skill_id == "SK003"
    )

    assert text[python_match.start_char:python_match.end_char] == "Python"


def test_texte_sans_competence(references):
    results = extract_exact_matches(
        "Nous recherchons une personne motivée et dynamique.",
        "fr",
        references,
    )

    assert results == []


def test_rejette_une_langue_invalide(references):
    with pytest.raises(ValueError):
        extract_exact_matches("Python", "de", references)
