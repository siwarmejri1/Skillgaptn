
"""Outils de calcul de similarité cosinus pour l'extraction de compétences."""

import numpy as np
from numpy.typing import NDArray


def cosine_similarity_matrix(
    candidate_embeddings: NDArray[np.float32],
    reference_embeddings: NDArray[np.float32],
) -> NDArray[np.float32]:
    """Calcule les similarités cosinus entre candidats et références.

    Paramètres :
        candidate_embeddings: Matrice des vecteurs candidats, de forme
            ``(nombre_de_candidats, dimension)``.
        reference_embeddings: Matrice des vecteurs de référence, de forme
            ``(nombre_de_références, dimension)``.

    Renvoie :
        Matrice de forme ``(nombre_de_candidats, nombre_de_références)``.
        Chaque cellule contient la similarité entre un candidat et une référence.

    Exceptions :
        ValueError : si les entrées ne sont pas des matrices 2D, si les
            dimensions de vecteur diffèrent lorsque les deux matrices ne sont
            pas vides, ou si elles contiennent des valeurs non finies.
    """
    # Utiliser un type numérique commun garantit des calculs et un résultat
    # homogènes, même si les tableaux fournis ont un autre type numérique.
    candidates = np.asarray(candidate_embeddings, dtype=np.float32)
    references = np.asarray(reference_embeddings, dtype=np.float32)

    # Chaque ligne doit représenter un vecteur et chaque colonne une dimension.
    if candidates.ndim != 2 or references.ndim != 2:
        raise ValueError("Both embedding inputs must be 2D arrays")

    # Des valeurs NaN ou infinies rendraient les produits et les normes invalides.
    if not np.isfinite(candidates).all() or not np.isfinite(references).all():
        raise ValueError("Embeddings must contain only finite values")

    n_candidates = candidates.shape[0]
    n_references = references.shape[0]

    # Préserver la forme attendue même si l'une des entrées ne contient aucun
    # vecteur ; aucune similarité n'est alors à calculer.
    if n_candidates == 0 or n_references == 0:
        return np.zeros((n_candidates, n_references), dtype=np.float32)

    # Le produit scalaire n'est défini ici que si les vecteurs partagent le
    # même nombre de dimensions.
    if candidates.shape[1] != references.shape[1]:
        raise ValueError("Embedding dimensions must match")

    # La norme de chaque ligne sert à ramener les vecteurs à une longueur
    # unitaire lors du calcul de la similarité cosinus.
    candidate_norms = np.linalg.norm(candidates, axis=1)
    reference_norms = np.linalg.norm(references, axis=1)

    denominator = np.outer(candidate_norms, reference_norms)

    # Le produit matriciel calcule en une opération les produits scalaires de
    # toutes les paires candidat-référence.
    dot_products = candidates @ references.T

    # Une norme nulle rendrait le dénominateur nul ; dans ce cas, définir la
    # similarité à zéro évite une division invalide.
    similarities = np.divide(
        dot_products,
        denominator,
        out=np.zeros_like(dot_products, dtype=np.float32),
        where=denominator != 0,
    )

    # Les arrondis numériques peuvent dépasser légèrement les bornes théoriques
    # de la similarité cosinus ; on les ramène dans l'intervalle [-1, 1].
    return np.clip(similarities, -1.0, 1.0).astype(np.float32)
