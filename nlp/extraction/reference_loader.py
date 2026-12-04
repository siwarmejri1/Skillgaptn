
"""Chargement et préparation du référentiel des compétences."""

import csv
from dataclasses import dataclass
from pathlib import Path


REQUIRED_COLUMNS = {"skill_id", "canonical_label", "aliases"}


@dataclass(frozen=True)
class SkillReference:
    """Représente une compétence canonique et ses alias."""

    skill_id: str
    canonical_label: str
    aliases: tuple[str, ...]


def load_skill_references(csv_path: str | Path) -> list[SkillReference]:
    """Charge les compétences depuis un fichier CSV.

    Le fichier doit contenir les colonnes skill_id, canonical_label et aliases.
    Les alias sont séparés par des points-virgules.

    Paramètres :
        csv_path: Chemin du fichier CSV.

    Renvoie :
        Liste des compétences et de leurs alias.

    Exceptions :
        ValueError : si le fichier ne respecte pas le format attendu.
        FileNotFoundError : si le fichier n'existe pas.
    """
    references = []
    seen_skill_ids = set()

    with Path(csv_path).open(
        mode="r",
        encoding="utf-8-sig",
        newline="",
    ) as csv_file:
        reader = csv.DictReader(csv_file)

        if reader.fieldnames is None:
            raise ValueError("Le fichier CSV est vide ou ne contient pas d'en-tête")

        missing_columns = REQUIRED_COLUMNS - set(reader.fieldnames)

        if missing_columns:
            raise ValueError(
                f"Colonnes manquantes dans le CSV : {sorted(missing_columns)}"
            )

        for row_number, row in enumerate(reader, start=2):
            skill_id = (row.get("skill_id") or "").strip()
            canonical_label = (row.get("canonical_label") or "").strip()
            aliases_text = row.get("aliases") or ""

            if not skill_id or not canonical_label:
                raise ValueError(
                    f"Identifiant ou libellé canonique manquant à la ligne {row_number}"
                )

            if skill_id in seen_skill_ids:
                raise ValueError(
                    f"Identifiant de compétence dupliqué : {skill_id}"
                )

            aliases = []
            seen_aliases = {canonical_label.casefold()}

            for alias in aliases_text.split(";"):
                alias = alias.strip()

                if alias and alias.casefold() not in seen_aliases:
                    aliases.append(alias)
                    seen_aliases.add(alias.casefold())

            references.append(
                SkillReference(
                    skill_id=skill_id,
                    canonical_label=canonical_label,
                    aliases=tuple(aliases),
                )
            )

            seen_skill_ids.add(skill_id)

    if not references:
        raise ValueError("Le référentiel ne contient aucune compétence")

    return references


def prepare_reference_lists(
    references: list[SkillReference],
) -> tuple[list[str], list[str], list[str]]:
    """Prépare les listes nécessaires à la comparaison des références.

    Chaque compétence produit une entrée pour son libellé canonique et
    une entrée pour chacun de ses alias.

    Renvoie :
        Trois listes alignées :
        - identifiants des compétences ;
        - formes de référence à comparer ;
        - libellés canoniques correspondants.
    """
    if not isinstance(references, list):
        raise TypeError("references doit être une liste")

    reference_skill_ids = []
    reference_labels = []
    reference_canonical_labels = []

    for reference in references:
        if not isinstance(reference, SkillReference):
            raise TypeError("Chaque élément doit être un SkillReference")

        forms = (reference.canonical_label, *reference.aliases)

        for form in forms:
            reference_skill_ids.append(reference.skill_id)
            reference_labels.append(form)
            reference_canonical_labels.append(reference.canonical_label)

    return (
        reference_skill_ids,
        reference_labels,
        reference_canonical_labels,
    )
