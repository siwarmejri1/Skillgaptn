
import numpy as np
import pytest

from extraction.matching import select_best_matches


def test_selects_highest_similarity():
    scores = np.array([[0.60, 0.92, 0.75]], dtype=np.float32)

    results = select_best_matches(
        ["machine learning"],
        ["SK001", "SK002", "SK003"],
        ["Python", "Deep Learning", "Statistics"],
        scores,
        0.70,
    )

    assert results[0].skill_id == "SK002"
    assert results[0].similarity == pytest.approx(0.92)


def test_accepts_match_above_threshold():
    scores = np.array([[0.85]], dtype=np.float32)

    results = select_best_matches(
        ["SQL"],
        ["SK001"],
        ["SQL"],
        scores,
        0.70,
    )

    assert results[0].accepted is True


def test_rejects_match_below_threshold():
    scores = np.array([[0.55]], dtype=np.float32)

    results = select_best_matches(
        ["data analysis"],
        ["SK001"],
        ["Data Analysis"],
        scores,
        0.70,
    )

    assert results[0].accepted is False


def test_threshold_is_strict():
    scores = np.array([[0.70]], dtype=np.float32)

    results = select_best_matches(
        ["SQL"],
        ["SK001"],
        ["SQL"],
        scores,
        0.70,
    )

    assert results[0].accepted is False


def test_alias_maps_to_canonical_skill_id():
    scores = np.array([[0.95, 0.60]], dtype=np.float32)

    results = select_best_matches(
        ["apprentissage automatique"],
        ["SK001", "SK002"],
        ["machine learning", "Python"],
        scores,
        0.70,
    )

    assert results[0].skill_id == "SK001"
    assert results[0].matched_form == "machine learning"


def test_returns_one_match_per_candidate():
    scores = np.array(
        [[0.90, 0.20], [0.30, 0.85]],
        dtype=np.float32,
    )

    results = select_best_matches(
        ["Python", "SQL"],
        ["SK001", "SK002"],
        ["Python", "SQL"],
        scores,
        0.70,
    )

    assert len(results) == 2
    assert results[0].skill_id == "SK001"
    assert results[1].skill_id == "SK002"


def test_returns_empty_list_for_no_candidates():
    scores = np.empty((0, 1), dtype=np.float32)

    results = select_best_matches(
        [],
        ["SK001"],
        ["Python"],
        scores,
        0.70,
    )

    assert results == []


def test_rejects_inconsistent_matrix_shape():
    scores = np.array([[0.90, 0.80]], dtype=np.float32)

    with pytest.raises(ValueError):
        select_best_matches(
            ["Python"],
            ["SK001"],
            ["Python"],
            scores,
            0.70,
        )


def test_rejects_invalid_threshold():
    scores = np.array([[0.90]], dtype=np.float32)

    with pytest.raises(ValueError):
        select_best_matches(
            ["Python"],
            ["SK001"],
            ["Python"],
            scores,
            1.5,
        )



def test_rejects_inconsistent_canonical_labels():
    """Vérifie que chaque forme possède un libellé canonique."""
    scores = np.array([[0.90, 0.80]], dtype=np.float32)

    with pytest.raises(ValueError):
        select_best_matches(
            candidates=["Python"],
            reference_skill_ids=["SK001", "SK002"],
            reference_labels=["Python", "SQL"],
            similarities=scores,
            threshold=0.70,
            reference_canonical_labels=["Python"],
        )

