
"""Pipeline principal d'extraction des compétences."""

from extraction.candidate_generation import generate_candidate_ngrams
from extraction.embeddings import load_embedding_model, encode_texts
from extraction.similarity import cosine_similarity_matrix
from extraction.matching import select_best_matches
from extraction.reference_loader import (
    SkillReference,
    prepare_reference_lists,
)
from preprocessing.cleaning import clean_text


def extract_skills(
    text: str,
    language: str,
    references: list[SkillReference],
    threshold: float = 0.75,
    model=None,
):
    """Détecte les compétences présentes dans un texte.

    Paramètres :
        text : Texte de l'offre d'emploi ou du CV.
        language : Langue du texte ('fr' ou 'en').
        references : Référentiel des compétences.
        threshold : Seuil minimal de similarité.
        model : Modèle d'embeddings (facultatif).

    Renvoie :
        Liste des compétences détectées et de leurs scores.
    """
    if not isinstance(text, str):
        raise TypeError("text doit être une chaîne de caractères")

    if not text.strip():
        return []

    if language not in {"fr", "en"}:
        raise ValueError("language doit être 'fr' ou 'en'")

    if not 0 <= threshold <= 1:
        raise ValueError("threshold doit être compris entre 0 et 1")

    # 1. Nettoyer le texte
    cleaned_text = clean_text(text)

    # 2. Générer les candidats de compétences
    candidates = generate_candidate_ngrams(cleaned_text, language)

    if not candidates:
        return []

    candidate_texts = [candidate.text for candidate in candidates]

    # 3. Préparer le référentiel
    skill_ids, labels, canonical_labels = prepare_reference_lists(
        references
    )

    # 4. Charger le modèle d'embeddings
    if model is None:
        model = load_embedding_model()

    # 5. Transformer les candidats et références en vecteurs
    candidate_embeddings = encode_texts(candidate_texts, model)
    reference_embeddings = encode_texts(labels, model)

    # 6. Calculer les similarités
    similarities = cosine_similarity_matrix(
        candidate_embeddings,
        reference_embeddings,
    )

    # 7. Sélectionner les meilleures correspondances
    results = select_best_matches(
        candidates=candidate_texts,
        reference_skill_ids=skill_ids,
        reference_labels=labels,
        similarities=similarities,
        threshold=threshold,
        reference_canonical_labels=canonical_labels,
    )

    return [result for result in results if result.accepted]
