
"""Tests du réglage du seuil de similarité."""

import pytest

from evaluation.threshold_tuning import tune_similarity_threshold


def test_selectionne_le_seuil_avec_le_meilleur_f1():
    """Vérifie que le seuil avec le meilleur F1-score est sélectionné."""

    result = tune_similarity_threshold(
        gold_skill_ids=["python", "sql", None],
        predicted_skill_ids=["python", "sql", "python"],
        similarity_scores=[0.90, 0.60, 0.80],
        thresholds=[0.70, 0.85, 0.95],
    )

    assert result.best is not None
    assert result.best.threshold == 0.85
    assert result.best.precision == pytest.approx(1.0)
    assert result.best.recall == pytest.approx(0.5)
    assert result.best.f1_score == pytest.approx(2 / 3)


def test_respecte_la_precision_minimale():
    """Vérifie que le seuil retenu respecte la précision exigée."""

    result = tune_similarity_threshold(
        gold_skill_ids=["python", "sql", None],
        predicted_skill_ids=["python", "sql", "python"],
        similarity_scores=[0.90, 0.60, 0.80],
        thresholds=[0.70, 0.85, 0.95],
        minimum_precision=0.90,
    )

    assert result.best is not None
    assert result.best.precision >= 0.90


def test_retourne_aucun_meilleur_seuil_si_precision_non_atteinte():
    """Vérifie le résultat lorsqu'aucun seuil ne respecte la précision minimale."""

    result = tune_similarity_threshold(
        gold_skill_ids=["python", "sql"],
        predicted_skill_ids=["python", "sql"],
        similarity_scores=[0.60, 0.50],
        thresholds=[0.95],
        minimum_precision=0.80,
    )

    assert result.best is None
    assert len(result.evaluations) == 1


def test_un_score_egal_au_seuil_est_rejete():
    """Vérifie qu'un score égal au seuil n'est pas accepté."""

    result = tune_similarity_threshold(
        gold_skill_ids=["python"],
        predicted_skill_ids=["python"],
        similarity_scores=[0.80],
        thresholds=[0.80],
    )

    assert result.best is not None
    assert result.best.true_positives == 0
    assert result.best.false_negatives == 1


def test_rejette_des_listes_de_longueurs_differentes():
    """Vérifie que les listes doivent avoir la même longueur."""

    with pytest.raises(ValueError):
        tune_similarity_threshold(
            gold_skill_ids=["python", "sql"],
            predicted_skill_ids=["python"],
            similarity_scores=[0.90, 0.80],
            thresholds=[0.70],
        )


def test_rejette_une_liste_de_scores_vide():
    """Vérifie que les données d'évaluation ne peuvent pas être vides."""

    with pytest.raises(ValueError):
        tune_similarity_threshold(
            gold_skill_ids=[],
            predicted_skill_ids=[],
            similarity_scores=[],
            thresholds=[0.70],
        )


def test_rejette_un_seuil_hors_intervalle():
    """Vérifie que les seuils restent dans l'intervalle [-1, 1]."""

    with pytest.raises(ValueError):
        tune_similarity_threshold(
            gold_skill_ids=["python"],
            predicted_skill_ids=["python"],
            similarity_scores=[0.90],
            thresholds=[1.20],
        )
