
"""Unit tests for the section detection module."""

import pytest

from preprocessing.section_detection import (
    detect_sections,
    identify_section,
    normalize_header,
)


def test_normalize_header() -> None:
    """Accents, case and heading punctuation should be normalized."""
    assert normalize_header("  PROFIL RECHERCHÉ : ") == "profil recherche"


def test_identify_french_heading() -> None:
    """A French heading should map to its canonical section."""
    assert identify_section("Compétences requises") == "required_skills"


def test_identify_english_heading() -> None:
    """An English heading should map to its canonical section."""
    assert identify_section("What we offer") == "benefits"


def test_unknown_heading_returns_none() -> None:
    """An unknown heading should not be assigned to a section."""
    assert identify_section("Informations complémentaires") is None


def test_detect_sections_in_french_job_offer() -> None:
    """A French job offer should be split into recognized sections."""
    text = (
        "Présentation de l'entreprise\n"
        "Entreprise spécialisée en informatique.\n"
        "Missions\n"
        "Développer des applications Python.\n"
        "Profil recherché\n"
        "Expérience avec SQL et Docker.\n"
        "Avantages\n"
        "Télétravail possible."
    )

    result = detect_sections(text)

    assert "company" in result
    assert "missions" in result
    assert "required_profile" in result
    assert "benefits" in result

    assert "informatique" in result["company"]
    assert "Python" in result["missions"]
    assert "SQL" in result["required_profile"]


def test_detect_sections_without_headings() -> None:
    """Text without recognized headings should remain one section."""
    text = (
        "Nous recherchons un Data Analyst. "
        "Le candidat maîtrise Python et SQL."
    )

    result = detect_sections(text)

    assert result == {"description": text}


def test_repeated_sections_are_combined() -> None:
    """Repeated headings of the same category should be combined."""
    text = (
        "Missions\n"
        "Développer des applications.\n"
        "Missions\n"
        "Analyser les données."
    )

    result = detect_sections(text)

    assert result["missions"] == (
        "Développer des applications.\nAnalyser les données."
    )


def test_empty_text_returns_empty_dictionary() -> None:
    """Empty or whitespace-only text should return an empty dictionary."""
    assert detect_sections("") == {}
    assert detect_sections("   \n  ") == {}


def test_non_string_input_raises_type_error() -> None:
    """A non-string input should raise TypeError."""
    with pytest.raises(TypeError):
        detect_sections(None)  # type: ignore[arg-type]
