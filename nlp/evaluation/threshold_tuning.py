
"""Réglage du seuil de similarité du modèle M2."""

from dataclasses import dataclass
from math import isfinite
from typing import Sequence


# Grille provisoire : seuils de 0,50 à 0,95 par pas de 0,01.
# Cette grille pourra être ajustée avec le corpus annoté d'A2.
DEFAULT_THRESHOLDS = tuple(
    value / 100 for value in range(50, 96)
)


@dataclass(frozen=True)
class ThresholdMetrics:
    """Résultats d'évaluation obtenus pour un seuil donné."""

    threshold: float
    precision: float
    recall: float
    f1_score: float
    true_positives: int
    false_positives: int
    false_negatives: int


@dataclass(frozen=True)
class ThresholdTuningResult:
    """Résultat global du réglage du seuil de similarité."""

    best: ThresholdMetrics | None
    evaluations: tuple[ThresholdMetrics, ...]


def _validate_inputs(
    gold_skill_ids: Sequence[str | None],
    predicted_skill_ids: Sequence[str | None],
    similarity_scores: Sequence[float],
    thresholds: Sequence[float],
    minimum_precision: float | None,
) -> None:
    """Vérifie la cohérence des données utilisées pour l'évaluation."""

    # Les trois listes principales doivent contenir le même nombre d'éléments.
    if not (
        len(gold_skill_ids)
        == len(predicted_skill_ids)
        == len(similarity_scores)
    ):
        raise ValueError("Les listes principales doivent avoir la même longueur.")

    if not similarity_scores:
        raise ValueError("Les données d'évaluation ne doivent pas être vides.")

    if not thresholds:
        raise ValueError("La liste des seuils ne doit pas être vide.")

    # Vérifier les identifiants de compétences.
    for skill_id in (*gold_skill_ids, *predicted_skill_ids):
        if skill_id is not None and (
            not isinstance(skill_id, str) or not skill_id.strip()
        ):
            raise ValueError("Les identifiants doivent être des chaînes non vides ou None.")

    # Vérifier que les scores sont des nombres finis.
    for score in similarity_scores:
        if not isinstance(score, (int, float)) or not isfinite(score):
            raise ValueError("Chaque score doit être un nombre fini.")

    # Une similarité cosinus doit rester dans l'intervalle [-1, 1].
    if any(score < -1 or score > 1 for score in similarity_scores):
        raise ValueError("Les scores de similarité doivent être compris entre -1 et 1.")

    # Vérifier les seuils proposés.
    for threshold in thresholds:
        if not isinstance(threshold, (int, float)) or not isfinite(threshold):
            raise ValueError("Chaque seuil doit être un nombre fini.")
        if threshold < -1 or threshold > 1:
            raise ValueError("Chaque seuil doit être compris entre -1 et 1.")

    # La précision minimale, si elle est fournie, doit être entre 0 et 1.
    if minimum_precision is not None:
        if not 0 <= minimum_precision <= 1:
            raise ValueError("La précision minimale doit être comprise entre 0 et 1.")


def _evaluate_threshold(
    gold_skill_ids: Sequence[str | None],
    predicted_skill_ids: Sequence[str | None],
    similarity_scores: Sequence[float],
    threshold: float,
) -> ThresholdMetrics:
    """Calcule la précision, le rappel et le F1-score pour un seuil."""

    true_positives = 0
    false_positives = 0
    false_negatives = 0

    for gold_id, predicted_id, score in zip(
        gold_skill_ids,
        predicted_skill_ids,
        similarity_scores,
    ):
        # Une prédiction est retenue uniquement si son score dépasse le seuil.
        accepted = predicted_id is not None and score > threshold

        # Une prédiction correcte doit avoir le même identifiant que la référence.
        correct = accepted and predicted_id == gold_id

        if correct:
            true_positives += 1
        elif accepted:
            # Une compétence prédite à tort est un faux positif.
            false_positives += 1

        if gold_id is not None and not correct:
            # Une compétence attendue mais non retrouvée est un faux négatif.
            false_negatives += 1

    # Calculer les métriques en évitant les divisions par zéro.
    precision = (
        true_positives / (true_positives + false_positives)
        if true_positives + false_positives > 0
        else 0.0
    )

    recall = (
        true_positives / (true_positives + false_negatives)
        if true_positives + false_negatives > 0
        else 0.0
    )

    f1_score = (
        2 * precision * recall / (precision + recall)
        if precision + recall > 0
        else 0.0
    )

    return ThresholdMetrics(
        threshold=float(threshold),
        precision=precision,
        recall=recall,
        f1_score=f1_score,
        true_positives=true_positives,
        false_positives=false_positives,
        false_negatives=false_negatives,
    )


def tune_similarity_threshold(
    gold_skill_ids: Sequence[str | None],
    predicted_skill_ids: Sequence[str | None],
    similarity_scores: Sequence[float],
    thresholds: Sequence[float] = DEFAULT_THRESHOLDS,
    minimum_precision: float | None = None,
) -> ThresholdTuningResult:
    """
    Recherche le meilleur seuil de similarité à partir de données annotées.

    Args:
        gold_skill_ids: Identifiants des compétences attendues.
        predicted_skill_ids: Identifiants proposés par M2 avant application du seuil.
        similarity_scores: Scores maximaux associés aux prédictions.
        thresholds: Seuils à tester.
        minimum_precision: Précision minimale exigée, si nécessaire.

    Returns:
        Les métriques de chaque seuil et le meilleur seuil retenu.
        Si aucun seuil ne respecte la précision minimale, best vaut None.
    """

    _validate_inputs(
        gold_skill_ids,
        predicted_skill_ids,
        similarity_scores,
        thresholds,
        minimum_precision,
    )

    # Évaluer successivement tous les seuils proposés.
    evaluations = tuple(
        _evaluate_threshold(
            gold_skill_ids,
            predicted_skill_ids,
            similarity_scores,
            threshold,
        )
        for threshold in thresholds
    )

    # Appliquer le filtre de précision minimale, s'il est demandé.
    eligible_results = [
        result
        for result in evaluations
        if minimum_precision is None
        or result.precision >= minimum_precision
    ]

    if not eligible_results:
        return ThresholdTuningResult(
            best=None,
            evaluations=evaluations,
        )

    # Maximiser le F1-score ; départager les égalités par la précision,
    # puis par le seuil le plus élevé.
    best_result = max(
        eligible_results,
        key=lambda result: (
            result.f1_score,
            result.precision,
            result.threshold,
        ),
    )

    return ThresholdTuningResult(
        best=best_result,
        evaluations=evaluations,
    )
