
import pytest

from extraction.reference_loader import (
    SkillReference,
    load_skill_references,
    prepare_reference_lists,
)


def test_loads_skill_references(tmp_path):
    """Vérifie le chargement des compétences depuis un CSV."""
    csv_file = tmp_path / "skills.csv"
    csv_file.write_text(
        "skill_id,canonical_label,aliases\n"
        "SK001,Python,python programming;Py\n"
        "SK002,SQL,Structured Query Language\n",
        encoding="utf-8",
    )

    references = load_skill_references(csv_file)

    assert len(references) == 2
    assert references[0].skill_id == "SK001"
    assert references[0].canonical_label == "Python"
    assert references[0].aliases == ("python programming", "Py")


def test_removes_duplicate_aliases(tmp_path):
    """Vérifie qu'un alias identique au libellé canonique est ignoré."""
    csv_file = tmp_path / "skills.csv"
    csv_file.write_text(
        "skill_id,canonical_label,aliases\n"
        "SK001,Python,python;PYTHON;Py\n",
        encoding="utf-8",
    )

    references = load_skill_references(csv_file)

    assert references[0].aliases == ("Py",)


def test_prepares_reference_lists():
    """Vérifie la préparation des formes canoniques et des alias."""
    references = [
        SkillReference(
            skill_id="SK001",
            canonical_label="Python",
            aliases=("python programming", "Py"),
        )
    ]

    skill_ids, labels, canonical_labels = prepare_reference_lists(references)

    assert skill_ids == ["SK001", "SK001", "SK001"]
    assert labels == ["Python", "python programming", "Py"]
    assert canonical_labels == ["Python", "Python", "Python"]


def test_rejects_missing_columns(tmp_path):
    """Vérifie que les colonnes obligatoires sont contrôlées."""
    csv_file = tmp_path / "skills.csv"
    csv_file.write_text(
        "skill_id,canonical_label\nSK001,Python\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError):
        load_skill_references(csv_file)


def test_rejects_duplicate_skill_ids(tmp_path):
    """Vérifie que les identifiants dupliqués sont rejetés."""
    csv_file = tmp_path / "skills.csv"
    csv_file.write_text(
        "skill_id,canonical_label,aliases\n"
        "SK001,Python,Py\n"
        "SK001,SQL,Structured Query Language\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError):
        load_skill_references(csv_file)


def test_rejects_empty_reference_file(tmp_path):
    """Vérifie qu'un référentiel sans compétence est rejeté."""
    csv_file = tmp_path / "skills.csv"
    csv_file.write_text(
        "skill_id,canonical_label,aliases\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError):
        load_skill_references(csv_file)


def test_rejects_invalid_reference_type():
    """Vérifie que la préparation refuse les objets incorrects."""
    with pytest.raises(TypeError):
        prepare_reference_lists(["Python"])
