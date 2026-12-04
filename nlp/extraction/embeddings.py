
"""Outils de création d'embeddings multilingues pour des textes."""

from functools import lru_cache

import numpy as np
from numpy.typing import NDArray
from sentence_transformers import SentenceTransformer


MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"


@lru_cache(maxsize=1)
def load_embedding_model(
    model_name: str = MODEL_NAME,
) -> SentenceTransformer:
    """Charge et met en cache le modèle d'embeddings multilingue.

    Paramètres :
        model_name: Nom du modèle Sentence Transformers à charger.

    Renvoie :
        Modèle Sentence Transformers chargé.

    Exceptions :
        ValueError : si le nom du modèle n'est pas une chaîne non vide.
    """
    # Refuser une chaîne vide avant de demander le chargement du modèle évite
    # un appel au chargeur avec une configuration manifestement invalide.
    if not isinstance(model_name, str) or not model_name.strip():
        raise ValueError("model_name must be a non-empty string")

    # Le cache limite les chargements répétés du même nom de modèle.
    return SentenceTransformer(model_name)


def encode_texts(
    texts: list[str],
    model: SentenceTransformer,
) -> NDArray[np.float32]:
    """Transforme une liste de textes en vecteurs d'embedding normalisés.

    L'option ``normalize_embeddings`` demande au modèle de normaliser chaque
    vecteur. Une liste vide produit un tableau de forme ``(0, 0)``.

    Paramètres :
        texts: Textes à encoder.
        model: Modèle Sentence Transformers utilisé pour l'encodage.

    Renvoie :
        Tableau ``float32`` contenant un vecteur par texte.

    Exceptions :
        TypeError : si ``texts`` n'est pas une liste ou si l'un de ses éléments
            n'est pas une chaîne de caractères.
    """
    # Valider la collection et ses éléments avant de les transmettre au modèle,
    # qui attend une séquence de textes.
    if not isinstance(texts, list):
        raise TypeError("texts must be a list")

    if not all(isinstance(text, str) for text in texts):
        raise TypeError("every item in texts must be a string")

    if not texts:
        # Retourner explicitement une matrice vide évite d'appeler le modèle
        # pour une entrée sans texte.
        return np.empty((0, 0), dtype=np.float32)

    # Demander au modèle des résultats numpy normalisés et désactiver la barre
    # de progression pour que cette fonction reste silencieuse côté terminal.
    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )

    # Garantir le type de sortie attendu par les étapes de similarité en aval.
    return np.asarray(embeddings, dtype=np.float32)
