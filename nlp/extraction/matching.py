
"""Associe des expressions candidates aux compétences de référence canoniques."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass
class SkillMatch:
    """Décrit la meilleure correspondance pour une expression candidate.

    Attributs :
        candidate: Expression candidate détectée dans le texte.
        skill_id: Identifiant canonique de la compétence.
        canonical_label: Libellé officiel de la compétence.
        matched_form: Libellé ou alias ayant obtenu le meilleur score.
        similarity: Score de similarité associé à cette forme.
        accepted: Indique si le score dépasse strictement le seuil.
    """

    candidate: str
    skill_id: str
    canonical_label: str
    matched_form: str
    similarity: float
    accepted: bool


def select_best_matches(
    candidates: list[str],
    reference_skill_ids: list[str],
    reference_labels: list[str],
    similarities: NDArray[np.float32],
    threshold: float,
    reference_canonical_labels: list[str] | None = None,
) -> list[SkillMatch]:
    """Sélectionne la meilleure référence pour chaque candidat.

    Plusieurs formes de référence peuvent partager le même identifiant.
    Chaque forme est associée à son libellé canonique.

    Si reference_canonical_labels n'est pas fourni, les libellés de référence
    sont utilisés comme libellés canoniques pour préserver la compatibilité.

    Paramètres :
        candidates: Expressions candidates à comparer.
        reference_skill_ids: Identifiants des compétences de référence.
        reference_labels: Libellés et alias à comparer.
        similarities: Matrice des scores candidat-référence.
        threshold: Seuil de similarité requis.
        reference_canonical_labels: Libellé canonique associé à chaque forme.

    Renvoie :
        Une correspondance par candidat, acceptée ou rejetée.
    """
    if not isinstance(candidates, list):
        raise TypeError("candidates must be a list")

    if not isinstance(reference_skill_ids, list):
        raise TypeError("reference_skill_ids must be a list")

    if not isinstance(reference_labels, list):
        raise TypeError("reference_labels must be a list")

    if not all(isinstance(item, str) for item in candidates):
        raise TypeError("every candidate must be a string")

    if not all(isinstance(item, str) for item in reference_skill_ids):
        raise TypeError("every skill ID must be a string")

    if not all(isinstance(item, str) for item in reference_labels):
        raise TypeError("every reference label must be a string")

    if reference_canonical_labels is None:
        canonical_labels = reference_labels
    else:
        if not isinstance(reference_canonical_labels, list):
            raise TypeError("reference_canonical_labels must be a list")

        if not all(isinstance(item, str) for item in reference_canonical_labels):
            raise TypeError("every canonical label must be a string")

        canonical_labels = reference_canonical_labels

    if not isinstance(threshold, (int, float)) or isinstance(threshold, bool):
        raise TypeError("threshold must be a number")

    if not np.isfinite(threshold):
        raise ValueError("threshold must be finite")

    if not -1.0 <= threshold <= 1.0:
        raise ValueError("threshold must be between -1 and 1")

    scores = np.asarray(similarities, dtype=np.float32)

    if scores.ndim != 2:
        raise ValueError("similarities must be a 2D matrix")

    if scores.shape != (len(candidates), len(reference_labels)):
        raise ValueError("similarity matrix dimensions do not match the inputs")

    if len(reference_skill_ids) != len(reference_labels):
        raise ValueError("each reference label must have a skill ID")

    if len(canonical_labels) != len(reference_labels):
        raise ValueError("each reference label must have a canonical label")

    if not np.isfinite(scores).all():
        raise ValueError("similarities must contain only finite values")

    if not candidates:
        return []

    if not reference_labels:
        raise ValueError("the reference list cannot be empty")

    results = []

    for candidate_index, candidate in enumerate(candidates):
        best_index = int(np.argmax(scores[candidate_index]))
        best_score = float(scores[candidate_index, best_index])

        results.append(
            SkillMatch(
                candidate=candidate,
                skill_id=reference_skill_ids[best_index],
                canonical_label=canonical_labels[best_index],
                matched_form=reference_labels[best_index],
                similarity=best_score,
                accepted=best_score > threshold,
            )
        )

    return results
