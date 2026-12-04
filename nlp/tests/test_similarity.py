
import numpy as np
import pytest

from extraction.similarity import cosine_similarity_matrix


def test_identical_vectors_have_similarity_one():
    candidates = np.array([[1.0, 0.0]], dtype=np.float32)
    references = np.array([[1.0, 0.0]], dtype=np.float32)

    result = cosine_similarity_matrix(candidates, references)

    assert result[0, 0] == pytest.approx(1.0)


def test_orthogonal_vectors_have_similarity_zero():
    candidates = np.array([[1.0, 0.0]], dtype=np.float32)
    references = np.array([[0.0, 1.0]], dtype=np.float32)

    result = cosine_similarity_matrix(candidates, references)

    assert result[0, 0] == pytest.approx(0.0)


def test_opposite_vectors_have_similarity_minus_one():
    candidates = np.array([[1.0, 0.0]], dtype=np.float32)
    references = np.array([[-1.0, 0.0]], dtype=np.float32)

    result = cosine_similarity_matrix(candidates, references)

    assert result[0, 0] == pytest.approx(-1.0)


def test_returns_correct_matrix_shape():
    candidates = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    references = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], dtype=np.float32)

    result = cosine_similarity_matrix(candidates, references)

    assert result.shape == (2, 3)


def test_returns_empty_matrix_when_candidates_are_empty():
    candidates = np.empty((0, 2), dtype=np.float32)
    references = np.array([[1.0, 0.0]], dtype=np.float32)

    result = cosine_similarity_matrix(candidates, references)

    assert result.shape == (0, 1)


def test_returns_empty_matrix_when_references_are_empty():
    candidates = np.array([[1.0, 0.0]], dtype=np.float32)
    references = np.empty((0, 2), dtype=np.float32)

    result = cosine_similarity_matrix(candidates, references)

    assert result.shape == (1, 0)


def test_rejects_incompatible_dimensions():
    candidates = np.array([[1.0, 0.0]], dtype=np.float32)
    references = np.array([[1.0, 0.0, 0.0]], dtype=np.float32)

    with pytest.raises(ValueError):
        cosine_similarity_matrix(candidates, references)


def test_rejects_non_finite_values():
    candidates = np.array([[np.nan, 0.0]], dtype=np.float32)
    references = np.array([[1.0, 0.0]], dtype=np.float32)

    with pytest.raises(ValueError):
        cosine_similarity_matrix(candidates, references)


def test_zero_vector_returns_zero_similarity():
    candidates = np.array([[0.0, 0.0]], dtype=np.float32)
    references = np.array([[1.0, 0.0]], dtype=np.float32)

    result = cosine_similarity_matrix(candidates, references)

    assert result[0, 0] == pytest.approx(0.0)
