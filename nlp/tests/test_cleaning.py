
"""Unit tests for the SkillGap TN text-cleaning module."""

import pytest

from preprocessing.cleaning import (
    clean_text,
    html_to_text,
    normalize_unicode,
    normalize_whitespace,
    remove_contact_information,
)


def test_normalize_unicode() -> None:
    """Unicode normalization should standardize apostrophes and spaces."""
    text = "l’analyse\u00a0des données"
    result = normalize_unicode(text)

    assert result == "l'analyse des données"


def test_html_to_text_preserves_line_breaks() -> None:
    """HTML block elements should be separated by line breaks."""
    html = "<h2>Profil</h2><p>Python et SQL</p>"
    result = html_to_text(html)

    assert "Profil" in result
    assert "Python et SQL" in result
    assert "\n" in result


def test_remove_contact_information() -> None:
    """Contact details should be removed from the text."""
    text = (
        "Contact: recrutement@example.com "
        "https://example.com "
        "+216 22 123 456"
    )
    result = remove_contact_information(text)

    assert "recrutement@example.com" not in result
    assert "https://example.com" not in result
    assert "+216 22 123 456" not in result



def test_normalize_whitespace() -> None:
    """Extra spaces and blank lines should be normalized."""
    text = "  Python   developer  \n\n  SQL  "

    result = normalize_whitespace(text)

    assert result == "Python developer\nSQL"



def test_clean_text_preserves_technical_terms() -> None:
    """Technical expressions must remain unchanged after cleaning."""
    text = """
    <p>Compétences : C++, C#, .NET, Node.js et CI/CD.</p>
    """
    result = clean_text(text)

    assert "C++" in result
    assert "C#" in result
    assert ".NET" in result
    assert "Node.js" in result
    assert "CI/CD" in result


def test_clean_text_with_empty_input() -> None:
    """An empty input should return an empty string."""
    assert clean_text("") == ""
    assert clean_text("   ") == ""


def test_clean_text_rejects_non_string_input() -> None:
    """A non-string input should raise a TypeError."""
    with pytest.raises(TypeError):
        clean_text(None)  # type: ignore[arg-type]
