
import numpy as np
import pytest

from extraction.embeddings import encode_texts, load_embedding_model


class FakeEmbeddingModel:
    """Simulate a sentence-transformers model for unit tests."""

    def encode(
        self,
        texts,
        convert_to_numpy,
        normalize_embeddings,
        show_progress_bar,
    ):
        assert convert_to_numpy is True
        assert normalize_embeddings is True
        assert show_progress_bar is False

        return np.array(
            [[1.0, 0.0, 0.0] for _ in texts],
            dtype=np.float32,
        )


def test_encode_texts_returns_numpy_array():
    model = FakeEmbeddingModel()

    result = encode_texts(["Python", "Machine learning"], model)

    assert isinstance(result, np.ndarray)


def test_encode_texts_returns_correct_shape():
    model = FakeEmbeddingModel()

    result = encode_texts(["Python", "SQL"], model)

    assert result.shape == (2, 3)


def test_encode_texts_returns_empty_array_for_empty_list():
    model = FakeEmbeddingModel()

    result = encode_texts([], model)

    assert result.shape == (0, 0)


def test_encode_texts_rejects_non_list():
    model = FakeEmbeddingModel()

    with pytest.raises(TypeError):
        encode_texts("Python", model)


def test_encode_texts_rejects_non_string_items():
    model = FakeEmbeddingModel()

    with pytest.raises(TypeError):
        encode_texts(["Python", 123], model)


def test_load_embedding_model_rejects_empty_name():
    with pytest.raises(ValueError):
        load_embedding_model("")


def test_load_embedding_model_rejects_invalid_type():
    with pytest.raises(ValueError):
        load_embedding_model(None)
