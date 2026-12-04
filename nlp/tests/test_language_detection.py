
"""Unit tests for the language detection module."""

import pytest

from preprocessing.language_detection import (
    LanguageDetectionResult,
    detect_language,
)


def test_detect_french_text() -> None:
    """A sufficiently long French text should be detected as French."""
    text = (
        "Nous recherchons un analyste de données capable de "
        "maîtriser Python, SQL et les outils de visualisation. "
        "Le candidat devra également analyser les besoins "
        "des équipes et présenter les résultats."
    )

    result = detect_language(text)

    assert isinstance(result, LanguageDetectionResult)
    assert result.language == "fr"
    assert result.used_default is False


def test_detect_english_text() -> None:
    """A sufficiently long English text should be detected as English."""
    text = (
        "We are looking for a data analyst with strong skills "
        "in Python, SQL and data visualization. The candidate "
        "will analyze business requirements, prepare reports "
        "and communicate insights to different teams."
    )

    result = detect_language(text)

    assert result.language == "en"
    assert result.used_default is False


def test_short_text_uses_default_language() -> None:
    """A short text should use the configured default language."""
    result = detect_language("Python SQL")

    assert result.language == "fr"
    assert result.confidence == 0.0
    assert result.used_default is True


def test_custom_default_language() -> None:
    """The caller should be able to configure the default language."""
    result = detect_language(
        text="Python SQL",
        default_language="en",
    )

    assert result.language == "en"
    assert result.used_default is True


def test_invalid_default_language() -> None:
    """An unsupported default language should raise ValueError."""
    with pytest.raises(ValueError):
        detect_language(
            text="A sufficiently long text for testing.",
            default_language="de",
        )


def test_invalid_confidence_threshold() -> None:
    """A confidence threshold outside the range should be rejected."""
    with pytest.raises(ValueError):
        detect_language(
            text="A sufficiently long text for testing.",
            min_confidence=1.5,
        )


def test_non_string_input() -> None:
    """A non-string input should raise TypeError."""
    with pytest.raises(TypeError):
        detect_language(None)  # type: ignore[arg-type]
