
import pytest

from preprocessing.cv_section_detection import (
    identify_cv_section,
    detect_cv_sections,
)


def test_identify_french_skills_heading():
    assert identify_cv_section("Compétences techniques") == "skills"


def test_identify_english_experience_heading():
    assert identify_cv_section("Professional Experience") == "experience"


def test_identify_education_heading():
    assert identify_cv_section("Formation") == "education"


def test_identify_projects_heading():
    assert identify_cv_section("Personal Projects") == "projects"


def test_identify_languages_heading():
    assert identify_cv_section("Langues parlées") == "languages"


def test_unknown_heading_returns_none():
    assert identify_cv_section("Centres d'intérêt") is None


def test_detect_cv_sections_in_french():
    cv_text = """
    Compétences
    Python, SQL et Power BI.

    Expérience professionnelle
    Développement d'applications avec Python.

    Formation
    Licence en informatique.

    Projets
    Création d'un tableau de bord.

    Langues
    Français, anglais.
    """

    result = detect_cv_sections(cv_text)

    assert result["skills"] == "Python, SQL et Power BI."
    assert result["experience"] == (
        "Développement d'applications avec Python."
    )
    assert result["education"] == "Licence en informatique."
    assert result["projects"] == "Création d'un tableau de bord."
    assert result["languages"] == "Français, anglais."


def test_detect_cv_without_headings():
    cv_text = "Python, SQL et Java."

    assert detect_cv_sections(cv_text) == {"other": cv_text}


def test_repeated_cv_sections_are_combined():
    cv_text = """
    Compétences
    Python.

    Compétences techniques
    SQL.
    """

    result = detect_cv_sections(cv_text)

    assert result["skills"] == "Python.\nSQL."


def test_empty_text_returns_empty_dictionary():
    assert detect_cv_sections("") == {}


def test_non_string_input_raises_type_error():
    with pytest.raises(TypeError):
        detect_cv_sections(None)
